"""Multi-seed stability of exact temporal LOO (reuses analyze_temporal_loo.py)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_temporal_loo import (
    REQUIRED_EXACT_META,
    REQUIRED_FULL_NPZ,
    REQUIRED_LOO_NPZ,
    _describe_per_node,
    _json_clean,
    _nanmean_safe,
    _require_keys,
    _validate_pair_seed,
    bootstrap_agreement,
    find_single_dir,
    fmt,
    fmt_ci,
    rank_bins,
    safe_pearson,
    safe_spearman,
    top_quartile_overlap,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/amazon_computers_temporal_loo")
    parser.add_argument("--exact-dir", default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Seeds to compare (default: model_seeds from config).")
    parser.add_argument("--expected-num-exact", type=int, default=None,
                        help="Prefix count of subset_pos for pilots (default: full saved subset).")
    parser.add_argument("--split-path", default=None)
    parser.add_argument("--exact-subset-path", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    base = Path(args.results_dir)
    exact_dir = Path(args.exact_dir) if args.exact_dir else find_single_dir(base, f"exact_ep{args.epochs}_")
    meta = json.loads((exact_dir / "run_meta.json").read_text(encoding="utf-8"))
    _require_keys(meta, REQUIRED_EXACT_META, str(exact_dir / "run_meta.json"))

    epochs = int(meta["effective_epochs"])
    split_hash = str(meta["split_hash"])
    cfg_hash = str(meta["config_hash"])
    post_start = 49 if epochs >= 50 else None

    seeds = sorted(int(s) for s in (args.seeds if args.seeds is not None else meta["full_config"]["temporal_loo"]["model_seeds"]))
    if len(seeds) < 2:
        raise ValueError(f"Inter-seed stability requires >= 2 seeds; got {seeds}.")

    found_seeds = sorted(int(p.name.split("_")[1]) for p in exact_dir.glob("seed_*") if p.is_dir())
    missing_seeds = sorted(set(seeds) - set(found_seeds))
    if missing_seeds:
        raise ValueError(f"Missing exact seed directories {missing_seeds} (found={found_seeds}).")

    split = torch.load(Path(args.split_path or meta["split_meta"]["split_path"]), weights_only=False)
    subset = torch.load(Path(args.exact_subset_path or meta["exact_subset_meta"]["exact_subset_path"]), weights_only=False)
    if split["split_hash"] != split_hash or subset["split_hash"] != split_hash:
        raise ValueError("split_hash mismatch against split/subset artifacts.")

    n_train = int(split["train_idx"].numel())
    full_pos = np.asarray(subset["subset_pos"], dtype=np.int64)
    if args.expected_num_exact is not None:
        if not (1 <= args.expected_num_exact <= full_pos.size):
            raise ValueError(f"--expected-num-exact must be in 1..{full_pos.size}.")
        expected_pos = full_pos[: args.expected_num_exact]
    else:
        expected_pos = full_pos
    n_exact = int(expected_pos.size)

    deg_bins_all = np.asarray(subset["deg_bins"], dtype=np.int32)
    hom_bins_all = np.asarray(subset["hom_bins"], dtype=np.int32)
    oracle_hom_bins_all = rank_bins(np.asarray(subset["oracle_hom_all_train"], dtype=np.float64), n_bins=4)

    print("=== Experiment C: Exact-LOO Inter-Seed Stability ===")
    print(f"Exact dir  : {exact_dir} (cfg_hash={cfg_hash}, split_hash={split_hash})")
    print(f"Seeds      : {seeds} | epochs={epochs} | exact targets={n_exact}/{full_pos.size}")

    exact_by_seed = {}
    mismatches: list[str] = []
    for seed in seeds:
        s_dir = exact_dir / f"seed_{seed}"
        with np.load(s_dir / "full.npz") as fz:
            _require_keys(fz, REQUIRED_FULL_NPZ, str(s_dir / "full.npz"))
            assert str(fz["split_hash"].item()) == split_hash
            assert str(fz["config_hash"].item()) == cfg_hash
            _validate_pair_seed(int(fz["seed"].item()), int(fz["pair_seed"].item()), seed,
                                str(s_dir / "full.npz"), False, mismatches)
            full_p = fz["p_true_train"].astype(np.float64)
            assert full_p.shape == (epochs, n_train)
            val_end = float(fz["val_acc"][-1])
            loss_end = float(fz["train_loss"][-1])

        pos_list, m_list = [], []
        max_diff = 0.0
        for lf in sorted(s_dir.glob("loo_pos_*.npz")):
            with np.load(lf) as lz:
                _require_keys(lz, REQUIRED_LOO_NPZ, str(lf))
                assert str(lz["split_hash"].item()) == split_hash
                assert str(lz["config_hash"].item()) == cfg_hash
                _validate_pair_seed(int(lz["seed"].item()), int(lz["pair_seed"].item()), seed,
                                    str(lf), False, mismatches)
                pos = int(lz["target_pos"].item())
                pf_i = lz["p_true_full_i"].astype(np.float64)
                pl_i = lz["p_true_loo_i"].astype(np.float64)
                max_diff = max(max_diff, float(np.max(np.abs(pf_i - full_p[:, pos]))))
                pos_list.append(pos)
                m_list.append(pf_i - pl_i)

        actual_pos = np.asarray(pos_list, dtype=np.int64)
        missing = np.setdiff1d(expected_pos, actual_pos)
        unexpected = np.setdiff1d(actual_pos, expected_pos)
        if np.unique(actual_pos).size != actual_pos.size or missing.size or unexpected.size:
            raise ValueError(f"Seed {seed}: subset mismatch (missing={missing.tolist()}, unexpected={unexpected.tolist()}).")
        assert max_diff < 1e-6

        idx_map = {int(p): i for i, p in enumerate(pos_list)}
        m_arr = np.asarray([m_list[idx_map[int(p)]] for p in expected_pos], dtype=np.float64)
        exact_by_seed[seed] = m_arr
        m_end = m_arr[:, -1]
        print(
            f"  seed {seed}: full_val={val_end:.4f}, fit_loss={loss_end:.4f} | "
            f"M(T) mean={m_end.mean():+.4f}, std={m_end.std():.4f}, "
            f"frac>0={(m_end > 0).mean():.3f}, MR>0.5={100.0 * (m_end > 0.5).mean():.2f}%"
        )

    pairs = [(seeds[i], seeds[j]) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
    ck_eps = sorted({e for e in (1, 5, 10, 25, 50, 100, 150, 200, 250, epochs) if e <= epochs})

    print("\n--- 1. Inter-Seed Exact-LOO Agreement Across Epochs (mean across seed pairs) ---")
    print("  ep | rho_mean | r_mean | jacc_ta | prec25_ta | M_std_avg | MR>0.5%")
    ep_table = {}
    for ep in ck_eps:
        t = ep - 1
        rhos = [safe_spearman(exact_by_seed[a][:, t], exact_by_seed[b][:, t]) for a, b in pairs]
        rs = [safe_pearson(exact_by_seed[a][:, t], exact_by_seed[b][:, t]) for a, b in pairs]
        ovs = [top_quartile_overlap(exact_by_seed[a][:, t], exact_by_seed[b][:, t]) for a, b in pairs]
        stds = [float(exact_by_seed[s][:, t].std()) for s in seeds]
        mrs = [float(100.0 * (exact_by_seed[s][:, t] > 0.5).mean()) for s in seeds]
        print(
            f"{ep:4d} | {fmt(_nanmean_safe(rhos)):>8s} | {fmt(_nanmean_safe(rs)):>6s} | "
            f"{fmt(_nanmean_safe([o[0] for o in ovs])):>7s} | {fmt(_nanmean_safe([o[1] for o in ovs])):>9s} | "
            f"{np.mean(stds):9.4f} | {np.mean(mrs):6.2f}%"
        )
        ep_table[f"ep{ep}"] = {"rho_mean": _nanmean_safe(rhos), "r_mean": _nanmean_safe(rs), "m_std_avg": float(np.mean(stds))}

    print(f"\n--- 2. Pairwise Bootstrap 95% CIs (B={args.n_bootstrap}) ---")
    rng = np.random.default_rng(args.bootstrap_seed)
    boot_epochs = [(epochs, epochs - 1)]
    if post_start is not None and epochs != 50:
        boot_epochs.insert(0, (50, post_start))
    pair_cis = {}
    for ep_lbl, t_idx in boot_epochs:
        pair_cis[f"ep{ep_lbl}"] = {}
        print(f"  [epoch {ep_lbl}]")
        for a, b in pairs:
            res = bootstrap_agreement(exact_by_seed[a][:, t_idx], exact_by_seed[b][:, t_idx], args.n_bootstrap, rng)
            pair_cis[f"ep{ep_lbl}"][f"s{a}_vs_s{b}"] = res
            tie_flag = " [tie]" if res["has_boundary_tie"] else ""
            print(f"    s{a} vs s{b}: rho={fmt_ci(res['spearman'])} | jac={fmt_ci(res['jaccard'])} | p25={fmt_ci(res['prec25'])}{tie_flag}")

    print("\n--- 3. Per-Node Temporal Curve Stability Across Seed Pairs ---")
    sp_lvl, pe_lvl, sp_dm, pe_dm = [], [], [], []
    for a, b in pairs:
        ma, mb = exact_by_seed[a], exact_by_seed[b]
        for i in range(n_exact):
            sp_lvl.append(safe_spearman(ma[i], mb[i]))
            pe_lvl.append(safe_pearson(ma[i], mb[i]))
        if epochs >= 2:
            da, db = np.diff(ma, axis=1), np.diff(mb, axis=1)
            for i in range(n_exact):
                sp_dm.append(safe_spearman(da[i], db[i]))
                pe_dm.append(safe_pearson(da[i], db[i]))
    lvl_sp_st = _describe_per_node(np.asarray(sp_lvl, dtype=np.float64), "M_i(t) Spearman ")
    lvl_pe_st = _describe_per_node(np.asarray(pe_lvl, dtype=np.float64), "M_i(t) Pearson  ")
    dm_sp_st = _describe_per_node(np.asarray(sp_dm, dtype=np.float64), "dM_i   Spearman ", thresholds=(0.3, 0.5, 0.7)) if sp_dm else None
    dm_pe_st = _describe_per_node(np.asarray(pe_dm, dtype=np.float64), "dM_i   Pearson  ", thresholds=(0.3, 0.5, 0.7)) if pe_dm else None

    print("\n--- 4. Stratified Exact-LOO Inter-Seed Stability (rank-balanced bins) ---")
    for title, bins_full in (
        ("deg_all rank-balanced bins", deg_bins_all),
        ("hom_train_neighbour rank-balanced bins", hom_bins_all),
        ("ORACLE hom_all rank-balanced bins", oracle_hom_bins_all),
    ):
        print(f"  [{title}]")
        print("    bin |  n | rho_end | rho_50+ | M_std_end")
        sub_bins = bins_full[expected_pos]
        for b in sorted(np.unique(sub_bins)):
            sel = np.flatnonzero(sub_bins == b)
            r_end, r_post = [], []
            if sel.size >= 3:
                for a, b_s in pairs:
                    r_end.append(safe_spearman(exact_by_seed[a][sel, -1], exact_by_seed[b_s][sel, -1]))
                    if post_start is not None:
                        r_post.append(_nanmean_safe([safe_spearman(exact_by_seed[a][sel, t], exact_by_seed[b_s][sel, t]) for t in range(post_start, epochs)]))
            stds = [float(exact_by_seed[s][sel, -1].std()) for s in seeds]
            print(
                f"    {b:3d} | {sel.size:2d} | {fmt(_nanmean_safe(r_end)) if r_end else '  n/a':>7s} | "
                f"{fmt(_nanmean_safe(r_post)) if (post_start is not None and r_post) else '  n/a':>7s} | {np.mean(stds):9.4f}"
            )

    out_json = Path(args.out_json) if args.out_json else (exact_dir / "exact_stability_summary.json")
    out_json.write_text(
        json.dumps(
            _json_clean({
                "split_hash": split_hash, "exact_config_hash": cfg_hash, "epochs": epochs,
                "seeds": seeds, "n_exact": n_exact, "epoch_table": ep_table,
                "pairwise_bootstrap_cis": pair_cis,
                "per_node_level_spearman": lvl_sp_st, "per_node_level_pearson": lvl_pe_st,
                "per_node_delta_spearman": dm_sp_st, "per_node_delta_pearson": dm_pe_st,
            }),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()