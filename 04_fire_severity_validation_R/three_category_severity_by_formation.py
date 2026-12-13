#!/usr/bin/env python3
# =============================================================================
# Three-category (2-11 / 12-17 / 18-20) within-block paired severity contrasts,
# pooled across formations and per vegetation formation.
#
# Cell construction: filter at block x CHRI-bin level (>=5 burnt px AND
# >=20 analysis-valid px), then take the unweighted mean of surviving bins
# within each category, with a vegetation-formation dimension. Also produces the
# per-CHRI-bin severity profile with adjacent differences and segment rates.
#
# Tests: Wilcoxon signed-rank + Hodges-Lehmann shift + block-bootstrap CI +
# % blocks showing the effect + exact sign test + sign-flip permutation +
# paired t; Holm adjustment across the 9 formations x 2 contrasts.
# =============================================================================
import os, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from osgeo import gdal
from scipy import stats
import pandas as pd

gdal.UseExceptions()
BASE = ("/media/patrick/Patricks_HD/Northern_rivers_NESP/Spatial_data/"
        "Remotely_sensed_datasets/Refugia_analysis")
CHRI_F = f"{BASE}/Final_decile_layers/TempMoist_combined.tif"
FESM_DIR = f"{BASE}/Final_decile_layers/fire_severity_comparison/warped_fesm_tifs"
VEGF_F = f"{BASE}/NDMI_2000_2025_dataset/vegForm_30m.tif"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

FESM_ORDER = [f"FESM{a}{b}_clipped.tif" for a, b in
              [("16", "17"), ("17", "18"), ("18", "19"), ("19", "20"),
               ("20", "21"), ("21", "22"), ("22", "23")]]
FESM_NODATA = -32768
RNG = np.random.default_rng(20261211)
BLOCK_PX = 100                      # 3-km blocks
MIN_BURN, MIN_VALID = 5, 20         # bin-level cell filter
MIN_PAIR_BLOCKS = 30                # min paired blocks for inference
UNDERPOWERED_BURN = 2000            # min burnt px in a formation for inference
N_BOOT = 2000
EXPECTED_BURNT = 10_344_791
CATS = [("2-11", 2, 11), ("12-17", 12, 17), ("18-20", 18, 20)]
VEGFULL = {1: "Dry Sclerophyll Forest (shrub/grass)", 2: "Dry Sclerophyll Forest (shrubby)",
           3: "Forested Wetlands", 4: "Freshwater Wetlands", 5: "Grasslands",
           6: "Grassy Woodlands", 7: "Heathlands", 8: "Not classified",
           9: "Rainforests", 10: "Saline Wetlands",
           11: "Wet Sclerophyll Forest (grassy)", 12: "Wet Sclerophyll Forest (shrubby)"}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rd(p):
    ds = gdal.Open(p)
    return ds.GetRasterBand(1).ReadAsArray(), ds.RasterXSize, ds.RasterYSize


def holm(pvals):
    """Return Holm-adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * p[i]
        running = max(running, adj)          # monotonicity enforcement
        out[i] = min(running, 1.0)
    return out


def hodges_lehmann(d):
    """Median of pairwise averages (d_i+d_j)/2, i<=j.  Robust shift estimate
    corresponding to the Wilcoxon signed-rank test."""
    d = np.sort(np.asarray(d, dtype=float))
    n = d.size
    if n > 4000:                              # subsample blocks for the O(n^2) step
        sel = RNG.choice(n, 4000, replace=False)
        d = np.sort(d[sel])
        n = d.size
    vals = []
    for i in range(n):
        vals.append((d[i:] + d[i]) / 2.0)
    allv = np.concatenate(vals)
    return float(np.median(allv))


def paired_stats(d, label):
    d = np.asarray(d, dtype=float)
    n = d.size
    nz = d[d != 0]
    nneg = int((d < 0).sum())
    wr = stats.wilcoxon(d)
    tt = stats.ttest_1samp(d, 0.0)
    st = stats.binomtest(nneg, int(nz.size), 0.5, alternative="two-sided")
    obs = float(np.median(d))
    perm = np.array([np.median(d * RNG.choice([-1.0, 1.0], size=n)) for _ in range(N_BOOT)])
    p_perm = float((np.abs(perm) >= abs(obs)).mean())
    boot = np.array([np.median(d[RNG.integers(0, n, n)]) for _ in range(N_BOOT)])
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return dict(contrast=label, n_blocks=n, n_exact_ties=int(n - nz.size),
                median_diff=round(obs, 4),
                boot_ci_lo=round(ci[0], 4), boot_ci_hi=round(ci[1], 4),
                hodges_lehmann=round(hodges_lehmann(d), 4),
                mean_diff=round(float(d.mean()), 4),
                pct_negative=round(100 * nneg / n, 1),
                wilcoxon_p=float(wr.pvalue), sign_test_p=float(st.pvalue),
                permutation_p=p_perm, paired_t_p=float(tt.pvalue),
                skew_diff=round(float(stats.skew(d)), 3))


def main():
    log("Loading rasters ...")
    chri, W, H = rd(CHRI_F)
    chri = chri.astype(np.int16)
    maxsev = np.zeros((H, W), dtype=np.int16)
    has = np.zeros((H, W), dtype=bool)
    for fn in FESM_ORDER:
        a, w, h = rd(os.path.join(FESM_DIR, fn))
        v = a != FESM_NODATA
        has |= v
        aa = np.where(v, a, 0).astype(np.int16)
        maxsev = np.where(v, np.maximum(maxsev, aa), maxsev)
        del a, v, aa
    veg, w, h = rd(VEGF_F)
    veg = np.where(veg > 0, veg, 0).astype(np.int16)

    analysis_valid = (chri >= 2) & (chri <= 20) & has
    frame = analysis_valid & (maxsev >= 2)
    assert int(frame.sum()) == EXPECTED_BURNT, f"frame drift {int(frame.sum()):,}"
    log(f"  burnt frame {int(frame.sum()):,} px | analysis-valid {int(analysis_valid.sum()):,}")

    ncb = int(np.ceil(W / BLOCK_PX))
    nblk = ncb * int(np.ceil(H / BLOCK_PX))
    yy, xx = np.indices((H, W))
    bid = ((yy // BLOCK_PX) * ncb + (xx // BLOCK_PX)).astype(np.int64)
    log(f"  blocks: {nblk:,} (3 km)")

    # ---------------- per-CHRI-bin severity profile (pooled, burnt frame) ----
    log("Per-bin severity profile ...")
    cv = chri.ravel()[frame.ravel()].astype(np.int64)
    sv = maxsev.ravel()[frame.ravel()].astype(np.float64)
    cnt = np.bincount(cv, minlength=21)
    sm = np.bincount(cv, weights=sv, minlength=21)
    hi = np.bincount(cv, weights=(sv >= 4).astype(float), minlength=21)
    prof = pd.DataFrame({"chri": np.arange(21), "n_burnt_px": cnt,
                         "mean_sev": np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan),
                         "p_medhigh_plus": np.where(cnt > 0, hi / np.maximum(cnt, 1), np.nan)})
    prof = prof[(prof.chri >= 2) & (prof.chri <= 20)].reset_index(drop=True)
    prof["d_mean_sev_next"] = prof.mean_sev.diff(-1).round(4)
    prof["d_p_medhigh_next"] = prof.p_medhigh_plus.diff(-1).round(4)
    prof.to_csv(f"{OUT}/a7_perbin_profile.csv", index=False)

    def rate(lo, hi_):
        s, e = prof.loc[prof.chri == lo, "mean_sev"].iloc[0], prof.loc[prof.chri == hi_, "mean_sev"].iloc[0]
        p0, p1 = (prof.loc[prof.chri == lo, "p_medhigh_plus"].iloc[0],
                  prof.loc[prof.chri == hi_, "p_medhigh_plus"].iloc[0])
        k = hi_ - lo
        return dict(seg=f"{lo}-{hi_}", per_bin_mean_sev=round((e - s) / k, 5),
                    per_bin_p_ge4=round((p1 - p0) / k, 5))
    rates = [rate(2, 17), rate(2, 11), rate(12, 17), rate(18, 20), rate(17, 20)]
    log("segment rates: " + "; ".join(f"{r['seg']}: {r['per_bin_mean_sev']:+.5f} sev/bin, "
                                      f"{r['per_bin_p_ge4']:+.5f} p_ge4/bin" for r in rates))
    log("  mean severity by bin (2->20): " +
        ", ".join(f"{r.chri}:{r.mean_sev:.3f}" for r in prof.itertuples()))
    log("  P(Med-High+) by bin (2->20): " +
        ", ".join(f"{r.chri}:{r.p_medhigh_plus:.3f}" for r in prof.itertuples()))
    dpm = prof["d_p_medhigh_next"].abs()
    big = prof.assign(step=prof.d_p_medhigh_next.abs()).nlargest(4, "step")[
        ["chri", "d_p_medhigh_next"]]
    log("  largest adjacent steps in P(Med-High+): " +
        "; ".join(f"{int(r.chri)}->{int(r.chri)+1}: {r.d_p_medhigh_next:+.4f}"
                  for r in big.itertuples()))

    # ---------------- block x formation x CHRI-bin cells ---------------------
    log("Aggregating block x formation x CHRI-bin cells ...")
    fr = frame.ravel()
    b_all = bid.ravel()[fr].astype(np.int64)
    v_all = veg.ravel()[fr].astype(np.int64)
    c_all = chri.ravel()[fr].astype(np.int64)
    ms_all = maxsev.ravel()[fr].astype(np.float64)

    key_bv = b_all * 16 + v_all
    NK = nblk * 16
    idx = key_bv * 21 + c_all
    n_burn = np.bincount(idx, minlength=NK * 21)
    sum_sev = np.bincount(idx, weights=ms_all, minlength=NK * 21)
    av = analysis_valid.ravel()
    key_av = (bid.ravel()[av].astype(np.int64) * 16 + veg.ravel()[av].astype(np.int64)) * 21 + \
        chri.ravel()[av].astype(np.int64)
    n_valid = np.bincount(key_av, minlength=NK * 21)
    keep = (n_burn >= MIN_BURN) & (n_valid >= MIN_VALID)
    kidx = np.where(keep)[0]
    kv, kc = np.divmod(kidx, 21)
    kbv, kvf = np.divmod(kv, 16)
    cell = pd.DataFrame({"block": kbv.astype(np.int64), "veg": kvf.astype(np.int64),
                         "bin": kc.astype(np.int64),
                         "mean_sev": sum_sev[kidx] / n_burn[kidx]})
    log(f"  block x formation x bin cells passing filter: {len(cell):,}")

    cat_of = {b: ci for ci, (nm, lo, hi_) in enumerate(CATS) for b in range(lo, hi_ + 1)}
    cell["cat"] = cell["bin"].map(cat_of)
    cells = (cell.groupby(["block", "veg", "cat"], sort=False)["mean_sev"]
                 .mean().reset_index(name="cell_sev"))
    log(f"  block x formation x category cells: {len(cells):,}")

    # ---------------- per-formation paired contrasts -------------------------
    log("Paired contrasts by formation ...")
    burn_by_veg = pd.Series(np.bincount(v_all, minlength=16))
    rows = []
    for vf in sorted(set(v_all.tolist())):
        sub = cells[cells.veg == vf]
        if sub.empty:
            continue
        wide = sub.pivot(index="block", columns="cat", values="cell_sev")
        nb = int(burn_by_veg[vf])
        for hi_name, other in [("18-20 vs 2-11", 0), ("18-20 vs 12-17", 1)]:
            jn = wide[[2, other]].dropna()
            d = (jn.iloc[:, 0] - jn.iloc[:, 1]).to_numpy()
            n = d.size
            if n == 0:
                rows.append(dict(vegform_id=vf, formation=VEGFULL.get(vf, str(vf)),
                                 contrast=hi_name, n_burnt_px=nb, n_blocks_paired=0,
                                 note="no paired blocks"))
                continue
            r = paired_stats(d, hi_name)
            note = ""
            if nb < UNDERPOWERED_BURN:
                note = f"under-powered ({nb:,} burnt px): descriptive only"
            elif n < MIN_PAIR_BLOCKS:
                note = f"too few paired blocks ({n} < {MIN_PAIR_BLOCKS})"
            r.update(vegform_id=vf, formation=VEGFULL.get(vf, str(vf)), n_burnt_px=nb,
                     n_blocks_paired=n, note=note)
            rows.append(r)
            log(f"  [{vf:>2}] {VEGFULL.get(vf, str(vf))[:32]:<32} {hi_name:<16} "
                f"n={n:>5}  med={r['median_diff']:+.4f} "
                f"[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
                f"{r['pct_negative']:>5.1f}% neg  p={r['wilcoxon_p']:.2e}")

    res = pd.DataFrame(rows)

    # pooled (all formations together): block x CHRI-bin cells with no formation
    # dimension, averaged to block x category.
    log("Pooled contrasts (all formations, block x category) ...")
    nblk_bins = nblk * 21
    idx_pb = b_all * 21 + c_all
    nb_pb = np.bincount(idx_pb, minlength=nblk_bins)
    ss_pb = np.bincount(idx_pb, weights=ms_all, minlength=nblk_bins)
    nv_pb = np.bincount(bid.ravel()[analysis_valid.ravel()].astype(np.int64) * 21 +
                        chri.ravel()[analysis_valid.ravel()].astype(np.int64),
                        minlength=nblk_bins)
    kp = np.where((nb_pb >= MIN_BURN) & (nv_pb >= MIN_VALID))[0]
    kb_p, kc_p = np.divmod(kp, 21)
    pcell = pd.DataFrame({"block": kb_p.astype(np.int64), "bin": kc_p.astype(np.int64),
                          "mean_sev": ss_pb[kp] / nb_pb[kp]})
    pcell["cat"] = pcell["bin"].map(cat_of)
    pooled_cells = (pcell.groupby(["block", "cat"], sort=False)["mean_sev"]
                        .mean().reset_index(name="cell_sev"))
    log(f"  block x bin pooled cells passing filter: {len(pcell):,}")
    wide_p = pooled_cells.pivot(index="block", columns="cat", values="cell_sev")
    pooled_rows = []
    for lbl, a, bb in [("18-20 vs 2-11", 2, 0), ("18-20 vs 12-17", 2, 1)]:
        jn = wide_p[[a, bb]].dropna()
        d = (jn.iloc[:, 0] - jn.iloc[:, 1]).to_numpy()
        r = paired_stats(d, lbl)
        r.update(vegform_id=0, formation="POOLED (all formations)",
                 n_burnt_px=int(frame.sum()), n_blocks_paired=int(d.size), note="")
        pooled_rows.append(r)
        log(f"  POOLED {lbl:<16} n={d.size:,} med={r['median_diff']:+.4f} "
            f"[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] {r['pct_negative']:.1f}% neg "
            f"p={r['wilcoxon_p']:.2e}")
    pooled = pd.DataFrame(pooled_rows)

    # Holm across the inferential formation-level tests
    inf = res[res.note.eq("") & res.n_blocks_paired.ge(MIN_PAIR_BLOCKS)].copy()
    inf["wilcoxon_p_holm"] = holm(inf.wilcoxon_p.tolist())
    res = res.merge(inf[["vegform_id", "contrast", "wilcoxon_p_holm"]],
                    on=["vegform_id", "contrast"], how="left")
    res.to_csv(f"{OUT}/a7_paired_contrasts_by_formation.csv", index=False)
    pooled.to_csv(f"{OUT}/a7_paired_contrasts_pooled.csv", index=False)

    # descriptive category means by formation (block-weighted, boot CI)
    desc = (cells.groupby(["veg", "cat"])["cell_sev"]
                .agg(n_blocks="size", mean_block_sev="mean").reset_index())
    boot_rows = []
    for (vf, ci), g in cells.groupby(["veg", "cat"]):
        x = g.cell_sev.to_numpy()
        if x.size < 30:
            boot_rows.append((vf, ci, np.nan, np.nan)); continue
        bs = np.array([x[RNG.integers(0, x.size, x.size)].mean() for _ in range(1000)])
        boot_rows.append((vf, ci, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))))
    bd = pd.DataFrame(boot_rows, columns=["veg", "cat", "ci_lo", "ci_hi"])
    desc = desc.merge(bd, on=["veg", "cat"])
    desc["cat_name"] = desc.cat.map({i: CATS[i][0] for i in range(3)})
    desc["formation"] = desc.veg.map(VEGFULL)
    desc.to_csv(f"{OUT}/a7_category_means_blockweighted.csv", index=False)

    sig = inf.groupby("vegform_id").apply(
        lambda g: bool((g.wilcoxon_p_holm < 0.05).any() and
                       (g.median_diff < 0).all()), include_groups=False)
    summary = dict(
        block_m=BLOCK_PX * 30, burnt_frame=int(frame.sum()),
        n_blocks_grid=int(nblk), min_cell=f">={MIN_BURN} burnt & >={MIN_VALID} valid px per bin",
        n_boot=N_BOOT, seed=20261211,
        largest_steps_p_medhigh=big.to_dict("records"),
        segment_rates=rates,
        perbin_profile=prof.to_dict("records"),
        pooled=pooled.to_dict("records"),
        formations_inferential=int(res.note.eq('').sum() // 2),
        formations_negative_med=int((inf.groupby("vegform_id").median_diff
                                     .apply(lambda s: (s < 0).all())).sum()),
        formations_significant_holm=int(sig.sum()),
        holm_tests=int(len(inf)),
    )
    with open(f"{OUT}/a7_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log("\n" + res.to_string(index=False, max_colwidth=22))
    log("DONE")


if __name__ == "__main__":
    main()
