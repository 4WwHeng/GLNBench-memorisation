"""
Epoch temporal LOO (partitioned + exact subset) for GLNBench.
"""

import os

# Must be set before importing torch / initializing CUDA
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import datetime as dt
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

# Support running from either repo root (run_temporal_loo.py) or experiments/*.py
_HERE = Path(__file__).resolve().parent
if (_HERE / "util").is_dir():
    REPO_ROOT = _HERE
elif (_HERE.parent / "util").is_dir():
    REPO_ROOT = _HERE.parent
else:
    REPO_ROOT = _HERE
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
import yaml
from torch_geometric.utils import remove_self_loops, to_undirected

from util.data import ensure_splits, load_dataset
from util.profiling import get_model

SELECTION_BASIS = "deg_all x hom_train_neighbour"
VALID_SAVE_SCOPES = ("eval", "sc", "all")


def configure_determinism(warn_only: bool = False) -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=warn_only)


def reset_rng(seed: int) -> None:
    s = int(seed) % (2**31 - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)


def _sha256_json(obj: dict) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_split_hash(split: dict) -> str:
    h = hashlib.sha256()
    meta = {
        "dataset_name": str(split["dataset_name"]),
        "normalize": bool(split["normalize"]),
        "num_nodes": int(split["num_nodes"]),
        "num_classes": int(split["num_classes"]),
        "split_seed": int(split["split_seed"]),
        "train_ratio": float(split["train_ratio"]),
        "val_ratio": float(split["val_ratio"]),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for key in ("train_idx", "val_idx", "test_idx", "y_original"):
        arr = split[key].detach().cpu().to(torch.int64).contiguous().numpy()
        h.update(key.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def compute_config_hash(
    cfg: dict,
    mode: str,
    effective_epochs: int,
    save_scope: str | None = None,
    save_full_exact: bool = False,
) -> str:
    m = cfg["model"]
    tr = cfg["training"]
    tl = cfg["temporal_loo"]
    spec = {
        "mode": mode,
        "dataset": {
            "name": str(cfg["dataset"]["name"]),
            "normalize": bool(cfg["dataset"].get("normalize", True)),
        },
        "noise": {
            "type": str(cfg.get("noise", {}).get("type", "clean")).lower(),
            "rate": float(cfg.get("noise", {}).get("rate", 0.0)),
        },
        "model": {
            "name": str(m.get("name", "gcn")),
            "hidden_channels": int(m.get("hidden_channels", 64)),
            "n_layers": int(m.get("n_layers", 2)),
            "dropout": float(m.get("dropout", 0.5)),
            "self_loop": bool(m.get("self_loop", True)),
            "use_residual": bool(m.get("use_residual", False)),
            "jk": str(m.get("jk", "none")),
            "normalization": str(m.get("normalization", "layer")),
            "heads": int(m.get("heads", 8)),
            "mlp_layers": int(m.get("mlp_layers", 1)),
            "train_eps": bool(m.get("train_eps", False)),
            "use_pe": bool(m.get("use_pe", False)),
            "pe_dim": int(m.get("pe_dim", 8)),
            "inner_gnn": str(m.get("inner_gnn", "gcn")),
            "pre_linear": bool(m.get("pre_linear", False)),
            "lin_res": bool(m.get("lin_res", False)),
            "mod_norm": str(m.get("mod_norm", "none")),
            "pre_ln": bool(m.get("pre_ln", False)),
        },
        "training": {
            "method": str(tr.get("method", "standard")).lower(),
            "lr": float(tr["lr"]),
            "weight_decay": float(tr["weight_decay"]),
            "epochs": int(effective_epochs),
            "mode": str(tr.get("mode", "transductive")).lower(),
        },
        "split": {
            "split_seed": int(tl["split_seed"]),
            "train_ratio": float(tl["train_ratio"]),
            "val_ratio": float(tl["val_ratio"]),
        },
    }
    if mode == "partitioned":
        spec["partitioned"] = {
            "partition_seed": int(tl["partition_seed"]),
            "shared_ratio": float(tl["shared_ratio"]),
            "candidate_ratio": float(tl["candidate_ratio"]),
            "save_scope": str(save_scope),
        }
        # Added only when enabled so standard Experiment A config_hash is unchanged
        if bool(tl.get("pin_exact_targets_in_sc", False)):
            spec["partitioned"]["pin_exact_targets_in_sc"] = True
            spec["partitioned"]["pin_exact_count"] = int(tl["pin_exact_count"])
            spec["partitioned"]["exact_subset_seed"] = int(tl["exact_subset_seed"])
            spec["partitioned"]["exact_subset_size"] = int(tl["exact_subset_size"])
    elif mode == "exact":
        spec["exact"] = {
            "exact_subset_seed": int(tl["exact_subset_seed"]),
            "exact_subset_size": int(tl["exact_subset_size"]),
            "selection_basis": SELECTION_BASIS,
            "save_full_exact": bool(save_full_exact),
        }
    return _sha256_json(spec)[:12]


def get_git_info() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def get_env_info(device: torch.device, warn_only_deterministic: bool) -> dict:
    gpu_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "gpu_name": gpu_name,
        "determinism": {
            "strict": not warn_only_deterministic,
            "warn_only": bool(warn_only_deterministic),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    noise_type = str(cfg.get("noise", {}).get("type", "clean")).lower()
    noise_rate = float(cfg.get("noise", {}).get("rate", 0.0))
    if noise_type != "clean" or noise_rate != 0.0:
        raise ValueError(
            f"Temporal LOO requires clean labels (type='clean', rate=0.0); "
            f"got ({noise_type!r}, {noise_rate})."
        )

    tr = cfg.get("training", {})
    if str(tr.get("method", "standard")).lower() != "standard":
        raise ValueError("Temporal LOO currently supports only training.method='standard'.")
    if str(tr.get("mode", "transductive")).lower() != "transductive":
        raise ValueError("Temporal LOO currently supports only transductive mode.")
    if tr.get("batch_size") is not None:
        raise ValueError("Temporal LOO currently requires full-graph transductive training (no batch_size).")
    if tr.get("sampler") is not None:
        raise ValueError("Temporal LOO currently does not support mini-batch samplers.")
    if bool(tr.get("early_stopping", False)):
        raise ValueError("Temporal LOO forbids early stopping; set training.early_stopping: false.")
    if int(tr.get("epochs", 0)) < 1:
        raise ValueError("training.epochs must be >= 1.")

    tl = cfg["temporal_loo"]
    tr_r = float(tl["train_ratio"])
    va_r = float(tl["val_ratio"])
    if not (0.0 < tr_r < 1.0 and 0.0 < va_r < 1.0 and tr_r + va_r < 1.0):
        raise ValueError("Invalid split ratios: require train_ratio > 0, val_ratio > 0, sum < 1.")
    sh_r = float(tl["shared_ratio"])
    ca_r = float(tl["candidate_ratio"])
    if not (0.0 < sh_r < 1.0 and 0.0 < ca_r < 1.0 and sh_r + ca_r < 1.0):
        raise ValueError("Invalid partition ratios: require shared_ratio > 0, candidate_ratio > 0, sum < 1.")
    save_scope = str(tl.get("save_scope", "eval")).lower()
    if save_scope not in VALID_SAVE_SCOPES:
        raise ValueError(f"Invalid temporal_loo.save_scope={save_scope!r}; choose from {VALID_SAVE_SCOPES}.")

    if bool(tl.get("pin_exact_targets_in_sc", False)):
        if "pin_exact_count" not in tl:
            raise ValueError(
                "temporal_loo.pin_exact_count must be set when pin_exact_targets_in_sc is true."
            )
        pin_n = int(tl["pin_exact_count"])
        ex_n = int(tl["exact_subset_size"])
        if not (1 <= pin_n <= ex_n):
            raise ValueError(
                f"temporal_loo.pin_exact_count ({pin_n}) must be in 1..exact_subset_size ({ex_n})."
            )
    return cfg


def load_clean_dataset(cfg: dict):
    ds_cfg = cfg["dataset"]
    data, num_classes = load_dataset(
        ds_cfg["name"],
        root=ds_cfg.get("root", "data"),
        normalize=bool(ds_cfg.get("normalize", True)),
    )
    # Raw clean labels preserved untouched; noise_operation is never invoked.
    return data, int(num_classes)


def verify_split(split: dict, data, num_classes: int, cfg: dict) -> None:
    tl = cfg["temporal_loo"]
    required = (
        "dataset_name", "normalize", "num_nodes", "num_classes",
        "split_seed", "train_ratio", "val_ratio",
        "train_idx", "val_idx", "test_idx", "y_original", "split_hash",
    )
    missing = [k for k in required if k not in split]
    if missing:
        raise ValueError(f"Split file is missing keys {missing}. Re-run --mode prepare --force.")

    if split["dataset_name"] != cfg["dataset"]["name"]:
        raise ValueError("Split dataset_name mismatch.")
    if bool(split["normalize"]) != bool(cfg["dataset"].get("normalize", True)):
        raise ValueError("Split normalize mismatch.")
    if int(split["num_nodes"]) != int(data.num_nodes):
        raise ValueError("Split num_nodes mismatch.")
    if int(split["num_classes"]) != int(num_classes):
        raise ValueError("Split num_classes mismatch.")
    if int(split["split_seed"]) != int(tl["split_seed"]):
        raise ValueError(
            f"Split split_seed mismatch (saved={split['split_seed']}, config={tl['split_seed']}). "
            f"Use a new split_path or pass --force."
        )
    if not np.isclose(float(split["train_ratio"]), float(tl["train_ratio"]), rtol=0.0, atol=1e-12):
        raise ValueError("Split train_ratio mismatch. Use a new split_path or pass --force.")
    if not np.isclose(float(split["val_ratio"]), float(tl["val_ratio"]), rtol=0.0, atol=1e-12):
        raise ValueError("Split val_ratio mismatch. Use a new split_path or pass --force.")
    if not torch.equal(data.y.cpu(), split["y_original"].cpu()):
        raise ValueError("Dataset labels differ from y_original saved with the split.")

    tr, va, te = split["train_idx"], split["val_idx"], split["test_idx"]
    for name, idx in (("train_idx", tr), ("val_idx", va), ("test_idx", te)):
        if idx.dim() != 1 or idx.dtype != torch.long:
            raise ValueError(f"{name} must be a 1D torch.long tensor.")
        if idx.numel() > 0 and (idx.min().item() < 0 or idx.max().item() >= data.num_nodes):
            raise ValueError(f"{name} contains out-of-range node indices.")
    if tr.numel() + va.numel() + te.numel() != data.num_nodes:
        raise ValueError("Split sizes do not sum to num_nodes.")
    if torch.unique(torch.cat([tr, va, te])).numel() != data.num_nodes:
        raise ValueError("Split indices overlap or fail to cover all nodes.")

    expected_hash = compute_split_hash(split)
    if split["split_hash"] != expected_hash:
        raise ValueError(f"Split hash mismatch (saved={split['split_hash']}, computed={expected_hash}).")


def verify_partitions(
    part_data: dict,
    split: dict,
    cfg: dict,
    exact_subset: dict | None = None,
) -> None:
    tl = cfg["temporal_loo"]
    required = (
        "split_hash", "partition_seed", "shared_ratio", "candidate_ratio",
        "n_train", "shared_size", "candidate_size", "independent_size", "partitions",
    )
    missing = [k for k in required if k not in part_data]
    if missing:
        raise ValueError(f"Partition file is missing keys {missing}. Re-run --mode prepare --force.")

    n_train = int(split["train_idx"].numel())
    if part_data["split_hash"] != split["split_hash"]:
        raise ValueError("Partition file does not match current split_hash. Re-run --mode prepare --force.")
    if int(part_data["partition_seed"]) != int(tl["partition_seed"]):
        raise ValueError("Partition partition_seed mismatch. Re-run --mode prepare --force.")
    if not np.isclose(float(part_data["shared_ratio"]), float(tl["shared_ratio"]), rtol=0.0, atol=1e-12):
        raise ValueError("Partition shared_ratio mismatch. Re-run --mode prepare --force.")
    if not np.isclose(float(part_data["candidate_ratio"]), float(tl["candidate_ratio"]), rtol=0.0, atol=1e-12):
        raise ValueError("Partition candidate_ratio mismatch. Re-run --mode prepare --force.")
    if int(part_data["n_train"]) != n_train:
        raise ValueError("Partition n_train mismatch.")

    n_s = int(part_data["shared_size"])
    n_c = int(part_data["candidate_size"])
    n_i = int(part_data["independent_size"])
    if n_s + n_c + n_i != n_train:
        raise ValueError("Partition sizes SS + SC + SI do not sum to n_train.")
    if len(part_data["partitions"]) != int(tl["max_partitions"]):
        raise ValueError(
            f"Partition count mismatch (saved={len(part_data['partitions'])}, config={tl['max_partitions']}). "
            f"Re-run --mode prepare --force."
        )

    pin_cfg = bool(tl.get("pin_exact_targets_in_sc", False))
    pin_saved = bool(part_data.get("pin_exact_targets_in_sc", False))
    if pin_cfg != pin_saved:
        raise ValueError(
            f"Partition pin_exact_targets_in_sc mismatch (saved={pin_saved}, config={pin_cfg}). "
            f"Use a separate partitions_path or pass --force."
        )

    expected_pinned = None
    if pin_cfg:
        if exact_subset is None:
            raise ValueError("verify_partitions requires exact_subset when pin_exact_targets_in_sc=True.")
        pin_n = int(tl["pin_exact_count"])
        if pin_n > n_c:
            raise ValueError(f"pin_exact_count ({pin_n}) exceeds candidate_size ({n_c}).")
        if int(part_data.get("pin_exact_count", -1)) != pin_n:
            raise ValueError(
                "Partition pin_exact_count mismatch. Use a separate partitions_path or pass --force."
            )
        expected_pinned = np.asarray(exact_subset["subset_pos"][:pin_n], dtype=np.int64)
        saved_pinned = np.asarray(part_data.get("pinned_pos", []))
        if (
            saved_pinned.ndim != 1
            or not np.issubdtype(saved_pinned.dtype, np.integer)
            or not np.array_equal(saved_pinned.astype(np.int64), expected_pinned)
        ):
            raise ValueError(
                "Partition pinned_pos does not match exact_subset['subset_pos'][:pin_exact_count]."
            )

    for p_idx, p in enumerate(part_data["partitions"]):
        counts = np.zeros(n_train, dtype=np.int8)
        for key, expected_len in (("ss_pos", n_s), ("sc_pos", n_c), ("si_pos", n_i)):
            arr = np.asarray(p[key])
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"Partition {p_idx} key {key} must be a 1D integer array.")
            if arr.size != expected_len:
                raise ValueError(f"Partition {p_idx} key {key} length {arr.size} != {expected_len}.")
            if arr.size > 0 and (arr.min() < 0 or arr.max() >= n_train):
                raise ValueError(f"Partition {p_idx} key {key} out of range [0, {n_train}).")
            counts[arr] += 1
        if not np.all(counts == 1):
            raise ValueError(f"Partition {p_idx} is not an exact disjoint cover of all training positions.")
        if pin_cfg and expected_pinned is not None:
            if not np.all(np.isin(expected_pinned, p["sc_pos"])):
                raise ValueError(f"Partition {p_idx} is missing pinned exact-LOO targets in sc_pos.")
            if np.any(np.isin(expected_pinned, p["si_pos"])) or np.any(np.isin(expected_pinned, p["ss_pos"])):
                raise ValueError(f"Partition {p_idx} places pinned targets outside sc_pos.")


def verify_exact_subset(subset: dict, split: dict, cfg: dict) -> None:
    tl = cfg["temporal_loo"]
    required = (
        "split_hash", "n_train", "exact_subset_size", "exact_subset_seed",
        "selection_basis", "subset_pos", "subset_global_idx", "hom_train_neighbour_train",
    )
    missing = [k for k in required if k not in subset]
    if missing:
        raise ValueError(f"Exact-subset file is missing keys {missing}. Re-run --mode prepare --force.")

    n_train = int(split["train_idx"].numel())
    if subset["split_hash"] != split["split_hash"]:
        raise ValueError("Exact subset does not match current split_hash. Re-run --mode prepare --force.")
    if int(subset["n_train"]) != n_train:
        raise ValueError("Exact subset n_train mismatch.")
    if subset["selection_basis"] != SELECTION_BASIS:
        raise ValueError(
            f"Exact subset selection_basis mismatch (saved={subset['selection_basis']!r}, expected={SELECTION_BASIS!r}). "
            f"Re-run --mode prepare --force."
        )
    if int(subset["exact_subset_size"]) != int(tl["exact_subset_size"]):
        raise ValueError("Exact subset size mismatch. Re-run --mode prepare --force.")
    if int(subset["exact_subset_seed"]) != int(tl["exact_subset_seed"]):
        raise ValueError("Exact subset seed mismatch. Re-run --mode prepare --force.")

    pos = np.asarray(subset["subset_pos"])
    expected_len = min(int(tl["exact_subset_size"]), n_train)
    if pos.ndim != 1 or not np.issubdtype(pos.dtype, np.integer) or pos.size != expected_len:
        raise ValueError("Exact subset subset_pos has invalid shape or dtype.")
    if pos.size > 0 and (pos.min() < 0 or pos.max() >= n_train):
        raise ValueError("Exact subset subset_pos contains out-of-range positions.")
    if pos.size > 1 and not np.all(pos[:-1] < pos[1:]):
        raise ValueError("Exact subset subset_pos must be strictly sorted and unique.")
    expected_global = split["train_idx"][pos].cpu().numpy()
    if not np.array_equal(np.asarray(subset["subset_global_idx"]), expected_global):
        raise ValueError("Exact subset global indices do not match split train_idx[subset_pos].")


def update_run_meta(
    out_root: Path,
    meta_immutable: dict,
    invocation: dict,
    force: bool,
) -> None:
    meta_path = out_root / "run_meta.json"
    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("config_hash", "split_hash", "mode", "effective_epochs", "save_scope", "save_full_exact"):
            if key in meta_immutable and existing.get(key) != meta_immutable[key]:
                if not force:
                    raise ValueError(
                        f"Output dir {out_root} has mismatched {key} "
                        f"(saved={existing.get(key)!r}, current={meta_immutable[key]!r}). "
                        f"Use a different --output-dir or pass --force."
                    )
        invocations = existing.get("invocations", []) if not force else []
    else:
        invocations = []

    invocations.append(invocation)
    payload = {**meta_immutable, "invocations": invocations}
    meta_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def build_model(cfg: dict, in_channels: int, out_channels: int, device: torch.device):
    m = cfg["model"]
    return get_model(
        model_name=m.get("name", "gcn"),
        in_channels=in_channels,
        hidden_channels=int(m.get("hidden_channels", 64)),
        out_channels=out_channels,
        mlp_layers=int(m.get("mlp_layers", 1)),
        train_eps=bool(m.get("train_eps", False)),
        heads=int(m.get("heads", 8)),
        n_layers=int(m.get("n_layers", 2)),
        dropout=float(m.get("dropout", 0.5)),
        self_loop=bool(m.get("self_loop", True)),
        use_residual=bool(m.get("use_residual", False)),
        normalization=m.get("normalization", "layer"),
        jk=m.get("jk", "none"),
        pre_linear=bool(m.get("pre_linear", False)),
        lin_res=bool(m.get("lin_res", False)),
        mod_norm=m.get("mod_norm", "none"),
        pre_ln=bool(m.get("pre_ln", False)),
        inner_gnn=m.get("inner_gnn", "gcn"),
    ).to(device)


def build_stratified_subset(
    data,
    train_idx: torch.Tensor,
    num_classes: int,
    subset_size: int,
    seed: int,
    split_hash: str,
) -> dict:
    """Stratify training nodes by deg_all x hom_train_neighbour (no val/test labels used)."""
    y_cpu = data.y.cpu()
    edge_no_sl, _ = remove_self_loops(data.edge_index.cpu())
    edge_undir = to_undirected(edge_no_sl, num_nodes=data.num_nodes)
    src, dst = edge_undir[0], edge_undir[1]

    # Graph degree uses structure only (no labels)
    deg_all = torch.bincount(src, minlength=data.num_nodes)

    # Training-neighbour homophily: reads labels strictly from train_idx
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    in_tr_dst = train_mask[dst]
    src_tr, dst_tr = src[in_tr_dst], dst[in_tr_dst]
    deg_tr = torch.bincount(src_tr, minlength=data.num_nodes)
    same_tr = (y_cpu[src_tr] == y_cpu[dst_tr]).float()
    same_cnt_tr = torch.zeros(data.num_nodes, dtype=torch.float32)
    same_cnt_tr.index_add_(0, src_tr, same_tr)
    hom_tr = torch.where(
        deg_tr > 0,
        same_cnt_tr / deg_tr.clamp(min=1).float(),
        torch.full((data.num_nodes,), float("nan")),
    )

    # Oracle full-graph homophily saved ONLY as a retrospective descriptor (never used in selection)
    same_all = (y_cpu[src] == y_cpu[dst]).float()
    same_cnt_all = torch.zeros(data.num_nodes, dtype=torch.float32)
    same_cnt_all.index_add_(0, src, same_all)
    oracle_hom_all = torch.where(
        deg_all > 0,
        same_cnt_all / deg_all.clamp(min=1).float(),
        torch.full((data.num_nodes,), float("nan")),
    )

    tr_deg = deg_all[train_idx].numpy()
    tr_hom_nbr = hom_tr[train_idx].numpy()
    n_train = int(train_idx.numel())

    def rank_bins(vals: np.ndarray, n_bins: int = 4) -> np.ndarray:
        bins = np.full(len(vals), -1, dtype=np.int32)
        valid = np.flatnonzero(~np.isnan(vals))
        if valid.size == 0:
            return bins
        order = valid[np.argsort(vals[valid], kind="stable")]
        k = min(n_bins, order.size)
        for b, chunk in enumerate(np.array_split(order, k)):
            bins[chunk] = b
        return bins

    deg_bins = rank_bins(tr_deg.astype(np.float64), n_bins=4)
    hom_bins = rank_bins(tr_hom_nbr.astype(np.float64), n_bins=4)

    rng = np.random.default_rng(int(seed))
    buckets: dict[tuple[int, int], list[int]] = {}
    for pos in range(n_train):
        key = (int(deg_bins[pos]), int(hom_bins[pos]))
        buckets.setdefault(key, []).append(pos)
    for key in buckets:
        arr = np.array(buckets[key], dtype=np.int64)
        rng.shuffle(arr)
        buckets[key] = arr.tolist()

    # Round-robin across non-empty strata (including bin -1 for 0 train-neighbour nodes)
    chosen = []
    keys = sorted(buckets.keys())
    target = min(int(subset_size), n_train)
    while len(chosen) < target:
        progressed = False
        for key in keys:
            if buckets[key]:
                chosen.append(buckets[key].pop())
                progressed = True
                if len(chosen) >= target:
                    break
        if not progressed:
            break

    chosen = np.sort(np.array(chosen, dtype=np.int64))
    tr_y = y_cpu[train_idx].numpy()
    class_counts_train = np.bincount(tr_y, minlength=num_classes)
    class_counts_subset = np.bincount(tr_y[chosen], minlength=num_classes)

    return {
        "split_hash": split_hash,
        "n_train": n_train,
        "exact_subset_size": int(subset_size),
        "exact_subset_seed": int(seed),
        "selection_basis": SELECTION_BASIS,
        "subset_pos": chosen,
        "subset_global_idx": train_idx[chosen].cpu().numpy(),
        "deg_all_train": tr_deg,
        "deg_tr_nbr_train": deg_tr[train_idx].numpy(),
        "hom_train_neighbour_train": tr_hom_nbr,
        "oracle_hom_all_train": oracle_hom_all[train_idx].numpy(),
        "deg_bins": deg_bins,
        "hom_bins": hom_bins,
        "class_counts_train": class_counts_train,
        "class_counts_subset": class_counts_subset,
    }


def cmd_prepare(cfg: dict, force: bool) -> None:
    tl = cfg["temporal_loo"]
    data, num_classes = load_clean_dataset(cfg)

    split_path = Path(tl["split_path"])
    split_path.parent.mkdir(parents=True, exist_ok=True)
    if split_path.exists() and not force:
        split = torch.load(split_path, weights_only=False)
        verify_split(split, data, num_classes, cfg)
        print(f"[REUSE] Verified existing split: {split_path} (hash={split['split_hash']})")
    else:
        train_mask, val_mask, test_mask = ensure_splits(
            data,
            seed=int(tl["split_seed"]),
            train_ratio=float(tl["train_ratio"]),
            val_ratio=float(tl["val_ratio"]),
        )
        split = {
            "dataset_name": cfg["dataset"]["name"],
            "normalize": bool(cfg["dataset"].get("normalize", True)),
            "num_nodes": int(data.num_nodes),
            "num_classes": int(num_classes),
            "split_seed": int(tl["split_seed"]),
            "train_ratio": float(tl["train_ratio"]),
            "val_ratio": float(tl["val_ratio"]),
            "train_idx": torch.sort(train_mask.nonzero(as_tuple=True)[0].cpu()).values,
            "val_idx": torch.sort(val_mask.nonzero(as_tuple=True)[0].cpu()).values,
            "test_idx": torch.sort(test_mask.nonzero(as_tuple=True)[0].cpu()).values,
            "y_original": data.y.clone().cpu(),
        }
        split["split_hash"] = compute_split_hash(split)
        verify_split(split, data, num_classes, cfg)
        torch.save(split, split_path)
        print(f"[SAVED] Split: {split_path} (hash={split['split_hash']})")

    train_idx = split["train_idx"]
    n_train = int(train_idx.numel())
    print(
        f"Nodes: {data.num_nodes} | Classes: {num_classes} | "
        f"Train: {n_train}, Val: {split['val_idx'].numel()}, Test: {split['test_idx'].numel()}"
    )

    # Exact-LOO validation subset prepared BEFORE partitions so targeted runs can pin it in SC
    sub_path = Path(tl["exact_subset_path"])
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    if sub_path.exists() and not force:
        subset = torch.load(sub_path, weights_only=False)
        verify_exact_subset(subset, split, cfg)
        print(f"[REUSE] Verified existing exact-LOO subset: {sub_path}")
    else:
        subset = build_stratified_subset(
            data,
            train_idx=train_idx,
            num_classes=num_classes,
            subset_size=int(tl["exact_subset_size"]),
            seed=int(tl["exact_subset_seed"]),
            split_hash=split["split_hash"],
        )
        verify_exact_subset(subset, split, cfg)
        torch.save(subset, sub_path)
        print(
            f"[SAVED] Exact-LOO subset ({len(subset['subset_pos'])} nodes, basis={SELECTION_BASIS}): {sub_path}"
        )

    c_tr = subset["class_counts_train"]
    c_sub = subset["class_counts_subset"]
    print("  Exact-subset class balance (train% vs subset%):")
    for cls_id in range(num_classes):
        tr_pct = 100.0 * c_tr[cls_id] / max(c_tr.sum(), 1)
        sub_pct = 100.0 * c_sub[cls_id] / max(c_sub.sum(), 1)
        print(f"    class {cls_id:2d}: train={c_tr[cls_id]:4d} ({tr_pct:5.1f}%) | subset={c_sub[cls_id]:3d} ({sub_pct:5.1f}%)")
    zero_nbr = int(np.isnan(subset["hom_train_neighbour_train"]).sum())
    print(f"  Training nodes with 0 labelled training neighbours (hom_tr=NaN, bin -1): {zero_nbr}")

    # Disjoint SS / SC / SI partitions (positions relative to train_idx)
    part_path = Path(tl["partitions_path"])
    part_path.parent.mkdir(parents=True, exist_ok=True)
    max_p = int(tl["max_partitions"])
    pin_cfg = bool(tl.get("pin_exact_targets_in_sc", False))
    if part_path.exists() and not force:
        part_data = torch.load(part_path, weights_only=False)
        verify_partitions(part_data, split, cfg, exact_subset=subset if pin_cfg else None)
        print(f"[REUSE] Verified existing partitions: {part_path}")
    else:
        p_seed = int(tl["partition_seed"])
        n_s = int(round(float(tl["shared_ratio"]) * n_train))
        n_c = int(round(float(tl["candidate_ratio"]) * n_train))
        n_i = n_train - n_s - n_c
        assert n_s > 0 and n_c > 0 and n_i > 0

        pinned_pos = None
        if pin_cfg:
            pin_n = int(tl["pin_exact_count"])
            if pin_n > n_c:
                raise ValueError(f"pin_exact_count ({pin_n}) exceeds candidate_size ({n_c}).")
            pinned_pos = np.asarray(subset["subset_pos"][:pin_n], dtype=np.int64)
            pool_mask = np.ones(n_train, dtype=bool)
            pool_mask[pinned_pos] = False
            pool_pos = np.flatnonzero(pool_mask)
            n_fill_c = n_c - int(pinned_pos.size)

        partitions = []
        for p in range(max_p):
            g = torch.Generator().manual_seed(p_seed + p)
            if pin_cfg and pinned_pos is not None:
                perm_pool = pool_pos[torch.randperm(pool_pos.size, generator=g).numpy()]
                sc_pos = np.sort(np.concatenate([pinned_pos, perm_pool[:n_fill_c]]))
                si_pos = np.sort(perm_pool[n_fill_c : n_fill_c + n_i])
                ss_pos = np.sort(perm_pool[n_fill_c + n_i :])
            else:
                perm = torch.randperm(n_train, generator=g).numpy()
                ss_pos = np.sort(perm[:n_s])
                sc_pos = np.sort(perm[n_s : n_s + n_c])
                si_pos = np.sort(perm[n_s + n_c :])
            partitions.append({"ss_pos": ss_pos, "sc_pos": sc_pos, "si_pos": si_pos})

        part_data = {
            "split_hash": split["split_hash"],
            "partition_seed": p_seed,
            "shared_ratio": float(tl["shared_ratio"]),
            "candidate_ratio": float(tl["candidate_ratio"]),
            "n_train": n_train,
            "shared_size": n_s,
            "candidate_size": n_c,
            "independent_size": n_i,
            "partitions": partitions,
        }
        if pin_cfg and pinned_pos is not None:
            part_data["pin_exact_targets_in_sc"] = True
            part_data["pin_exact_count"] = int(pinned_pos.size)
            part_data["pinned_pos"] = pinned_pos
        verify_partitions(part_data, split, cfg, exact_subset=subset if pin_cfg else None)
        torch.save(part_data, part_path)
        tag = f"targeted (pinned={pinned_pos.size})" if pin_cfg else "random"
        print(f"[SAVED] {max_p} {tag} partitions (SS={n_s}, SC={n_c}, SI={n_i}): {part_path}")

    if pin_cfg:
        pinned_pos = np.asarray(part_data["pinned_pos"], dtype=np.int64)
        non_pin = np.ones(n_train, dtype=bool)
        non_pin[pinned_pos] = False
        n_non_pin = int(non_pin.sum())
        non_pin_prob = (part_data["candidate_size"] - pinned_pos.size) / n_non_pin if n_non_pin > 0 else 0.0
        print(
            f"  [TARGETED] {pinned_pos.size} pinned targets appear in SC on EVERY partition (100% coverage); "
            f"non-pinned SC probability = {non_pin_prob:.4f}/partition."
        )

    for k in sorted({5, 10, 20, max_p}):
        if k <= len(part_data["partitions"]):
            sc_cov = np.zeros(n_train, dtype=np.int32)
            sym_cov = np.zeros(n_train, dtype=np.int32)
            for p in part_data["partitions"][:k]:
                sc_cov[p["sc_pos"]] += 1
                sym_cov[p["sc_pos"]] += 1
                sym_cov[p["si_pos"]] += 1
            print(
                f"  Coverage @ K={k:2d} | SC-only: mean={sc_cov.mean():.2f}, zero={(sc_cov == 0).sum()} | "
                f"Symmetric (SC+SI): mean={sym_cov.mean():.2f}, zero={(sym_cov == 0).sum()}"
            )


def train_fixed_epochs(
    cfg: dict,
    data,
    num_classes: int,
    fit_idx: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    epochs: int,
    pair_seed: int,
    device: torch.device,
    print_model_once: bool = False,
) -> dict:
    """Train for fixed epochs with NO early stopping and NO test-set evaluation."""
    tr_cfg = cfg["training"]
    lr = float(tr_cfg["lr"])
    weight_decay = float(tr_cfg["weight_decay"])

    reset_rng(pair_seed)
    model = build_model(cfg, data.num_features, num_classes, device)
    if print_model_once:
        print(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    n_train = int(train_idx.numel())
    p_true_train = torch.empty((epochs, n_train), dtype=torch.float32, device=device)
    train_loss = torch.empty(epochs, dtype=torch.float32, device=device)
    optim_loss_pre_step = torch.empty(epochs, dtype=torch.float32, device=device)
    val_loss = torch.empty(epochs, dtype=torch.float32, device=device)
    fit_acc = torch.empty(epochs, dtype=torch.float32, device=device)
    val_acc = torch.empty(epochs, dtype=torch.float32, device=device)

    reset_rng((int(pair_seed) + 1_000_000) % (2**31 - 1))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for epoch in range(epochs):
        # 1. Optimization step (train mode, dropout active)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data)
        loss = criterion(logits[fit_idx], data.y[fit_idx])
        loss.backward()
        optimizer.step()
        optim_loss_pre_step[epoch] = loss.detach()

        # 2. Consistent post-step evaluation snapshot (eval mode, no dropout, no test set)
        model.eval()
        with torch.no_grad():
            eval_logits = model(data)
            probs = F.softmax(eval_logits, dim=-1)
            p_true_train[epoch] = probs[train_idx, data.y[train_idx]]
            pred = eval_logits.argmax(dim=-1)

            train_loss[epoch] = criterion(eval_logits[fit_idx], data.y[fit_idx]).detach()
            val_loss[epoch] = criterion(eval_logits[val_idx], data.y[val_idx]).detach()
            fit_acc[epoch] = (pred[fit_idx] == data.y[fit_idx]).float().mean()
            val_acc[epoch] = (pred[val_idx] == data.y[val_idx]).float().mean()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_mb = 0.0
    elapsed_s = time.perf_counter() - t0

    return {
        "p_true_train": p_true_train.cpu().numpy(),
        "train_loss": train_loss.cpu().numpy(),
        "optim_loss_pre_step": optim_loss_pre_step.cpu().numpy(),
        "val_loss": val_loss.cpu().numpy(),
        "fit_acc": fit_acc.cpu().numpy(),
        "val_acc": val_acc.cpu().numpy(),
        "elapsed_s": float(elapsed_s),
        "peak_mb": float(peak_mb),
    }


def resolve_device(cfg: dict, cli_device: str | None) -> torch.device:
    req = cli_device or cfg.get("device", "cuda")
    if req == "cuda" and not torch.cuda.is_available():
        print("[WARNING] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(req)


def _check_npz_hashes(npz_path: Path, cfg_hash: str, split_hash: str, save_scope: str | None = None) -> None:
    with np.load(npz_path) as z:
        saved_cfg = str(z["config_hash"].item()) if "config_hash" in z.files else None
        saved_split = str(z["split_hash"].item()) if "split_hash" in z.files else None
        if saved_cfg != cfg_hash or saved_split != split_hash:
            raise ValueError(
                f"Existing file {npz_path} has mismatched hash "
                f"(cfg={saved_cfg}, split={saved_split}). Pass --force to overwrite."
            )
        if save_scope is not None:
            saved_scope = str(z["save_scope"].item()) if "save_scope" in z.files else None
            if saved_scope != save_scope:
                raise ValueError(
                    f"Existing file {npz_path} has save_scope={saved_scope!r} != {save_scope!r}. "
                    f"Pass --force to overwrite."
                )


def cmd_partitioned(cfg: dict, args) -> None:
    tl = cfg["temporal_loo"]
    device = resolve_device(cfg, args.device)
    data, num_classes = load_clean_dataset(cfg)
    split = torch.load(tl["split_path"], weights_only=False)
    verify_split(split, data, num_classes, cfg)

    pin_cfg = bool(tl.get("pin_exact_targets_in_sc", False))
    subset = None
    if pin_cfg:
        subset = torch.load(tl["exact_subset_path"], weights_only=False)
        verify_exact_subset(subset, split, cfg)
    part_data = torch.load(tl["partitions_path"], weights_only=False)
    verify_partitions(part_data, split, cfg, exact_subset=subset)

    epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else tl["model_seeds"])]
    num_p = int(args.num_partitions if args.num_partitions is not None else len(part_data["partitions"]))
    if num_p < 1 or num_p > len(part_data["partitions"]):
        raise ValueError(f"--num-partitions must be in 1..{len(part_data['partitions'])}.")
    save_scope = str(args.save_scope or tl.get("save_scope", "eval")).lower()

    cfg_hash = compute_config_hash(cfg, mode="partitioned", effective_epochs=epochs, save_scope=save_scope)
    out_root = Path(args.output_dir or tl["output_dir"]) / f"partitioned_ep{epochs}_{cfg_hash}"
    out_root.mkdir(parents=True, exist_ok=True)

    meta_immutable = {
        "mode": "partitioned",
        "config_hash": cfg_hash,
        "split_hash": split["split_hash"],
        "effective_epochs": epochs,
        "save_scope": save_scope,
        "epoch_convention": "post_step_eval_mode_0_indexed (index t = after optimizer step t+1)",
        "loss_convention": "train_loss = post-step eval-mode CE on fit_idx; optim_loss_pre_step = pre-step train-mode CE",
        "pair_seed_policy": "pair_seed = int(outer_seed) — matched init and dropout across partitions and exact LOO",
        "full_config": cfg,
        "split_meta": {
            "split_seed": int(split["split_seed"]),
            "train_ratio": float(split["train_ratio"]),
            "val_ratio": float(split["val_ratio"]),
            "num_nodes": int(split["num_nodes"]),
            "num_classes": int(split["num_classes"]),
            "n_train": int(split["train_idx"].numel()),
            "n_val": int(split["val_idx"].numel()),
            "n_test": int(split["test_idx"].numel()),
            "split_path": str(tl["split_path"]),
        },
        "partition_meta": {
            "partition_seed": int(part_data["partition_seed"]),
            "shared_ratio": float(part_data["shared_ratio"]),
            "candidate_ratio": float(part_data["candidate_ratio"]),
            "shared_size": int(part_data["shared_size"]),
            "candidate_size": int(part_data["candidate_size"]),
            "independent_size": int(part_data["independent_size"]),
            "partitions_path": str(tl["partitions_path"]),
            "pin_exact_targets_in_sc": pin_cfg,
            **(
                {
                    "pin_exact_count": int(tl["pin_exact_count"]),
                    "exact_subset_seed": int(subset["exact_subset_seed"]),
                    "exact_subset_size": int(subset["exact_subset_size"]),
                    "exact_subset_path": str(tl["exact_subset_path"]),
                }
                if pin_cfg and subset is not None
                else {}
            ),
        },
    }
    invocation = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seeds": seeds,
        "num_partitions": num_p,
        "git": get_git_info(),
        "env": get_env_info(device, args.warn_only_deterministic),
    }
    update_run_meta(out_root, meta_immutable, invocation, force=args.force)

    data = data.to(device)
    train_idx = split["train_idx"].to(device)
    val_idx = split["val_idx"].to(device)
    n_train = int(train_idx.numel())

    printed_model = False
    fit_times = []
    for seed in seeds:
        pair_seed = int(seed)
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for p_idx in range(num_p):
            out_file = seed_dir / f"part_{p_idx:03d}.npz"
            if out_file.exists() and not args.force:
                _check_npz_hashes(out_file, cfg_hash, split["split_hash"], save_scope=save_scope)
                print(f"[SKIP] {out_file}")
                continue

            part = part_data["partitions"][p_idx]
            ss_pos = np.asarray(part["ss_pos"], dtype=np.int64)
            sc_pos = np.asarray(part["sc_pos"], dtype=np.int64)
            si_pos = np.asarray(part["si_pos"], dtype=np.int64)

            if save_scope == "eval":
                eval_pos = np.concatenate([sc_pos, si_pos])
            elif save_scope == "sc":
                eval_pos = sc_pos.copy()
            else:
                eval_pos = np.arange(n_train, dtype=np.int64)

            fit_f = train_idx[torch.as_tensor(np.concatenate([ss_pos, sc_pos]), dtype=torch.long, device=device)]
            fit_g = train_idx[torch.as_tensor(np.concatenate([ss_pos, si_pos]), dtype=torch.long, device=device)]

            res_f = train_fixed_epochs(
                cfg, data, num_classes, fit_f, train_idx, val_idx,
                epochs, pair_seed, device, print_model_once=not printed_model,
            )
            printed_model = True
            res_g = train_fixed_epochs(
                cfg, data, num_classes, fit_g, train_idx, val_idx,
                epochs, pair_seed, device,
            )
            fit_times.extend([res_f["elapsed_s"], res_g["elapsed_s"]])

            # Probability columns correspond to eval_pos (positions within train_idx)
            np.savez(
                out_file,
                p_true_f=res_f["p_true_train"][:, eval_pos],
                p_true_g=res_g["p_true_train"][:, eval_pos],
                eval_pos=eval_pos,
                ss_pos=ss_pos,
                sc_pos=sc_pos,
                si_pos=si_pos,
                save_scope=np.array(save_scope),
                train_loss_f=res_f["train_loss"],
                train_loss_g=res_g["train_loss"],
                optim_loss_pre_step_f=res_f["optim_loss_pre_step"],
                optim_loss_pre_step_g=res_g["optim_loss_pre_step"],
                val_loss_f=res_f["val_loss"],
                val_loss_g=res_g["val_loss"],
                fit_acc_f=res_f["fit_acc"],
                fit_acc_g=res_g["fit_acc"],
                val_acc_f=res_f["val_acc"],
                val_acc_g=res_g["val_acc"],
                elapsed_s_f=np.float64(res_f["elapsed_s"]),
                elapsed_s_g=np.float64(res_g["elapsed_s"]),
                peak_mb_f=np.float64(res_f["peak_mb"]),
                peak_mb_g=np.float64(res_g["peak_mb"]),
                seed=np.int64(seed),
                pair_seed=np.int64(pair_seed),
                partition_idx=np.int64(p_idx),
                config_hash=np.array(cfg_hash),
                split_hash=np.array(split["split_hash"]),
            )
            print(
                f"[seed={seed} p={p_idx:03d}] "
                f"f: {res_f['elapsed_s']:.2f}s (fit_loss={res_f['train_loss'][-1]:.4f}, val={res_f['val_acc'][-1]:.4f}) | "
                f"g: {res_g['elapsed_s']:.2f}s (fit_loss={res_g['train_loss'][-1]:.4f}, val={res_g['val_acc'][-1]:.4f}) | "
                f"peak={max(res_f['peak_mb'], res_g['peak_mb']):.1f} MiB | cols={eval_pos.size}"
            )

    if fit_times:
        mean_t = float(np.mean(fit_times))
        max_p = len(part_data["partitions"])
        print(
            f"\nSaved under: {out_root}\n"
            f"Profile: mean {mean_t:.2f}s / model fit ({2 * mean_t:.2f}s / pair). "
            f"Est. {max_p} partitions x {len(seeds)} seeds = {mean_t * 2 * max_p * len(seeds) / 60:.1f} min."
        )


def cmd_exact(cfg: dict, args) -> None:
    tl = cfg["temporal_loo"]
    device = resolve_device(cfg, args.device)
    data, num_classes = load_clean_dataset(cfg)
    split = torch.load(tl["split_path"], weights_only=False)
    verify_split(split, data, num_classes, cfg)
    subset = torch.load(tl["exact_subset_path"], weights_only=False)
    verify_exact_subset(subset, split, cfg)

    epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else tl["model_seeds"])]
    subset_pos_all = np.asarray(subset["subset_pos"], dtype=np.int64)
    num_exact = int(args.num_exact if args.num_exact is not None else subset_pos_all.size)
    if num_exact < 1 or num_exact > subset_pos_all.size:
        raise ValueError(f"--num-exact must be in 1..{subset_pos_all.size}.")
    subset_pos = subset_pos_all[:num_exact]

    cfg_hash = compute_config_hash(
        cfg, mode="exact", effective_epochs=epochs, save_full_exact=bool(args.save_full_exact)
    )
    out_root = Path(args.output_dir or tl["output_dir"]) / f"exact_ep{epochs}_{cfg_hash}"
    out_root.mkdir(parents=True, exist_ok=True)

    meta_immutable = {
        "mode": "exact",
        "config_hash": cfg_hash,
        "split_hash": split["split_hash"],
        "effective_epochs": epochs,
        "save_full_exact": bool(args.save_full_exact),
        "epoch_convention": "post_step_eval_mode_0_indexed (index t = after optimizer step t+1)",
        "loss_convention": "train_loss = post-step eval-mode CE on fit_idx; optim_loss_pre_step = pre-step train-mode CE",
        "pair_seed_policy": "pair_seed = int(outer_seed) — matched init and dropout with partitioned LOO",
        "full_config": cfg,
        "split_meta": {
            "split_seed": int(split["split_seed"]),
            "train_ratio": float(split["train_ratio"]),
            "val_ratio": float(split["val_ratio"]),
            "num_nodes": int(split["num_nodes"]),
            "num_classes": int(split["num_classes"]),
            "n_train": int(split["train_idx"].numel()),
            "n_val": int(split["val_idx"].numel()),
            "n_test": int(split["test_idx"].numel()),
            "split_path": str(tl["split_path"]),
        },
        "exact_subset_meta": {
            "exact_subset_seed": int(subset["exact_subset_seed"]),
            "exact_subset_size": int(subset["exact_subset_size"]),
            "selection_basis": str(subset["selection_basis"]),
            "exact_subset_path": str(tl["exact_subset_path"]),
        },
    }
    invocation = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seeds": seeds,
        "num_exact": num_exact,
        "git": get_git_info(),
        "env": get_env_info(device, args.warn_only_deterministic),
    }
    update_run_meta(out_root, meta_immutable, invocation, force=args.force)

    data = data.to(device)
    train_idx = split["train_idx"].to(device)
    val_idx = split["val_idx"].to(device)
    n_train = int(train_idx.numel())

    for seed in seeds:
        pair_seed = int(seed)
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        full_file = seed_dir / "full.npz"
        if full_file.exists() and not args.force:
            _check_npz_hashes(full_file, cfg_hash, split["split_hash"])
            with np.load(full_file) as f:
                full_res = {k: f[k] for k in f.files}
            full_elapsed_s = float(full_res["elapsed_s"].item())
            full_peak_mb = float(full_res["peak_mb"].item())
            print(f"[REUSE] {full_file}")
        else:
            res = train_fixed_epochs(
                cfg, data, num_classes, train_idx, train_idx, val_idx,
                epochs, pair_seed, device, print_model_once=(seed == seeds[0]),
            )
            full_elapsed_s = float(res["elapsed_s"])
            full_peak_mb = float(res["peak_mb"])
            np.savez(
                full_file,
                p_true_train=res["p_true_train"],
                train_loss=res["train_loss"],
                optim_loss_pre_step=res["optim_loss_pre_step"],
                val_loss=res["val_loss"],
                fit_acc=res["fit_acc"],
                val_acc=res["val_acc"],
                elapsed_s=np.float64(full_elapsed_s),
                peak_mb=np.float64(full_peak_mb),
                seed=np.int64(seed),
                pair_seed=np.int64(pair_seed),
                config_hash=np.array(cfg_hash),
                split_hash=np.array(split["split_hash"]),
            )
            full_res = res
            print(
                f"[seed={seed} FULL] {full_elapsed_s:.2f}s "
                f"(fit_loss={res['train_loss'][-1]:.4f}, val={res['val_acc'][-1]:.4f}, peak={full_peak_mb:.1f} MiB)"
            )

        p_true_full_all = full_res["p_true_train"]
        for idx_k, pos in enumerate(subset_pos):
            pos = int(pos)
            out_file = seed_dir / f"loo_pos_{pos:05d}.npz"
            if out_file.exists() and not args.force:
                _check_npz_hashes(out_file, cfg_hash, split["split_hash"])
                continue

            keep = torch.ones(n_train, dtype=torch.bool, device=device)
            keep[pos] = False
            fit_loo = train_idx[keep]

            res_loo = train_fixed_epochs(
                cfg, data, num_classes, fit_loo, train_idx, val_idx,
                epochs, pair_seed, device,
            )
            payload = {
                "target_pos": np.int64(pos),
                "target_global_idx": np.int64(split["train_idx"][pos].item()),
                "p_true_full_i": p_true_full_all[:, pos],
                "p_true_loo_i": res_loo["p_true_train"][:, pos],
                "train_loss_loo": res_loo["train_loss"],
                "optim_loss_pre_step_loo": res_loo["optim_loss_pre_step"],
                "val_loss_loo": res_loo["val_loss"],
                "fit_acc_loo": res_loo["fit_acc"],
                "val_acc_loo": res_loo["val_acc"],
                "elapsed_s_loo": np.float64(res_loo["elapsed_s"]),
                "peak_mb_loo": np.float64(res_loo["peak_mb"]),
                "elapsed_s_full": np.float64(full_elapsed_s),
                "peak_mb_full": np.float64(full_peak_mb),
                "seed": np.int64(seed),
                "pair_seed": np.int64(pair_seed),
                "config_hash": np.array(cfg_hash),
                "split_hash": np.array(split["split_hash"]),
            }
            if args.save_full_exact:
                payload["p_true_train_loo"] = res_loo["p_true_train"]
            np.savez(out_file, **payload)
            if (idx_k + 1) % 10 == 0 or idx_k == 0 or (idx_k + 1) == len(subset_pos):
                m_final = float(p_true_full_all[-1, pos] - res_loo["p_true_train"][-1, pos])
                print(
                    f"[seed={seed} exact {idx_k + 1}/{len(subset_pos)}] "
                    f"pos={pos} ({res_loo['elapsed_s']:.2f}s, peak={res_loo['peak_mb']:.1f} MiB) | "
                    f"M_i(T)={m_final:+.4f}"
                )
    print(f"Saved exact LOO outputs under: {out_root}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="configs/amazon-computers_temporal_loo.yaml")
    parser.add_argument("--mode", choices=["prepare", "partitioned", "exact"], required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-partitions", type=int, default=None)
    parser.add_argument("--num-exact", type=int, default=None)
    parser.add_argument("--save-scope", choices=list(VALID_SAVE_SCOPES), default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--save-full-exact", action="store_true")
    parser.add_argument("--warn-only-deterministic", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_determinism(warn_only=args.warn_only_deterministic)
    cfg = load_config(args.config)

    if args.mode == "prepare":
        cmd_prepare(cfg, force=args.force)
    elif args.mode == "partitioned":
        cmd_partitioned(cfg, args)
    elif args.mode == "exact":
        cmd_exact(cfg, args)


if __name__ == "__main__":
    main()