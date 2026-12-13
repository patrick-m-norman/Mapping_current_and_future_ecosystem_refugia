#!/usr/bin/env python3
# =============================================================================
# Threshold-aligned assessment of whether CHRI >= 18 identifies a lower-severity
# burning regime, at block-level (honest) sample sizes.
#
# Frame: severity = max FESM class across the 7 fire seasons; analysis_valid =
# CHRI in [2,20] AND >=1 valid FESM year; burnt frame = analysis_valid &
# maxsev >= 2; primary spatial unit ~3 km blocks.
#
# Parts: (0) CHRI category comparison (3- and 4-bin schemes): pixel-weighted and
# block-level means, Kruskal-Wallis, within-block paired contrasts vs the 18-20
# category; (1) dose-response by CHRI bin; (2) within-block fixed-effects slope
# (linear + quadratic, block-clustered SEs); (3) threshold scan c=12..20;
# (4) changepoint (segmented/hinge) regression; (5) outcome models (block x bin
# binomial GLMs, cluster-robust by block); (6) per-block Spearman distribution;
# (7) sensitivities (block size, severity metric, Black-Summer-only, vegForm);
# (8) within-block severity-anomaly raster; summary md + json + CSVs.
# =============================================================================
import os, sys, time, json
import numpy as np
from osgeo import gdal
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

gdal.UseExceptions()

BASE = ("/media/patrick/Patricks_HD/Northern_rivers_NESP/Spatial_data/"
        "Remotely_sensed_datasets/Refugia_analysis")
CHRI_F  = f"{BASE}/Final_decile_layers/TempMoist_combined.tif"
FESM_DIR = f"{BASE}/Final_decile_layers/fire_severity_comparison/warped_fesm_tifs"
VEGF_F  = f"{BASE}/NDMI_2000_2025_dataset/vegForm_30m.tif"
OUT     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

FESM_ORDER = ["FESM1617_clipped.tif", "FESM1718_clipped.tif", "FESM1819_clipped.tif",
              "FESM1920_clipped.tif", "FESM2021_clipped.tif", "FESM2122_clipped.tif",
              "FESM2223_clipped.tif"]
BS_FILE = "FESM1920_clipped.tif"          # Black Summer severity (sensitivity)
FESM_NODATA = -32768
RNG = np.random.default_rng(20261208)

BLOCK_PX = {1: 33, 2: 67, 3: 100, 4: 133, 5: 167}
PRIMARY_BK = 3
CUTOFFS = list(range(12, 21))             # threshold scan
PSI_GRID = np.arange(2.0, 20.01, 0.25)    # changepoint grid (starts at 2: CHRI min)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def read_array(path):
    ds = gdal.Open(path)
    a = ds.GetRasterBand(1).ReadAsArray()
    return a, ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform(), ds.GetProjection(), ds

def fmt_p(p):
    if p is None or not np.isfinite(p): return "NA"
    if p < 1e-300: return "<1e-300"
    return f"{p:.2e}"

def yerr_of(mean, lo, hi, tag=""):
    """[lower_err, upper_err] for errorbar, clipped at 0 (boot CIs can invert
    on unstable bins); logs when clipping happens."""
    m = np.asarray(mean, dtype=float)
    e_lo = m - np.asarray(lo, dtype=float)
    e_hi = np.asarray(hi, dtype=float) - m
    bad = (e_lo < 0) | (e_hi < 0)
    if bad.any():
        log(f"  warning [{tag}]: clipping negative yerr at {int(bad.sum())} point(s)")
    return [np.maximum(e_lo, 0.0), np.maximum(e_hi, 0.0)]

# =============================================================================
# 1. LOAD  (CHRI + FESM stack -> severity metrics; frames; vegForm)
# =============================================================================
log("Loading CHRI ...")
chri, W, H, gt, proj, ds_chri = read_array(CHRI_F)
chri = chri.astype(np.int16)
chri_valid = (chri >= 2) & (chri <= 20)
log(f"  CHRI {W}x{H}; valid(2-20) = {int(chri_valid.sum()):,}")

log("Loading FESM stack -> max-severity / mean-given-burnt / last ...")
maxsev  = np.zeros((H, W), dtype=np.int16)
has_fesm = np.zeros((H, W), dtype=bool)
sum_burnt = np.zeros((H, W), dtype=np.float32)
n_burnt   = np.zeros((H, W), dtype=np.int8)
lastsev   = np.full((H, W), -1, dtype=np.int16)
bs1920    = None
for fn in FESM_ORDER:
    arr, w, h, _, _, ds = read_array(os.path.join(FESM_DIR, fn))
    assert (w, h) == (W, H), f"{fn} grid mismatch"
    ds = None
    if fn == BS_FILE:
        bs1920 = arr.astype(np.int16)
    valid = arr != FESM_NODATA
    has_fesm |= valid
    a = np.where(valid, arr, 0).astype(np.int16)
    burnt = a >= 2
    maxsev = np.where(valid, np.maximum(maxsev, a), maxsev)
    sum_burnt += np.where(burnt, a, 0).astype(np.float32)
    n_burnt   += burnt.astype(np.int8)
    lastsev = np.where(burnt, a, lastsev)
    del arr, valid, a, burnt
means_ev = np.where(n_burnt > 0, sum_burnt / np.maximum(n_burnt, 1),
                    np.nan).astype(np.float32)
burnt_px = (n_burnt > 0) & has_fesm
analysis_valid = chri_valid & has_fesm
bp_frame = analysis_valid & burnt_px          # burnt frame (max-severity)
log(f"  analysis-valid = {int(analysis_valid.sum()):,};  burnt frame = {int(bp_frame.sum()):,}")

log("Loading vegForm ...")
veg, _, _, _, _, ds_v = read_array(VEGF_F)
ds_v = None
veg = np.where(veg > 0, veg, 0).astype(np.int16)   # 0 = nodata/none

# =============================================================================
# 2. BLOCK MACHINERY
# =============================================================================
yy, xx = np.indices((H, W))
def make_bid(bs_px):
    ncb = int(np.ceil(W / bs_px))
    bid = ((yy // bs_px) * ncb + (xx // bs_px)).astype(np.int32)
    return bid, ncb * int(np.ceil(H / bs_px)), ncb

def flat(mask2d, bid, weights=None):
    m = mask2d.ravel()
    b = bid.ravel()
    if weights is None:
        return b[m], None
    return b[m], weights.ravel()[m]

def obs_table(bid, nblk, bs_px):
    """block x CHRI-bin observations: mean max-sev of burnt px per (block, bin)."""
    av = analysis_valid.ravel(); bp = bp_frame.ravel()
    b_id = bid.ravel()
    ch = chri.ravel().astype(np.int32)
    ms = maxsev.ravel().astype(np.float64)
    n_pix_bin  = np.bincount(b_id[av] * 21 + ch[av], minlength=nblk * 21)
    n_burn_bin = np.bincount(b_id[bp] * 21 + ch[bp], minlength=nblk * 21)
    sum_ms_bin = np.bincount(b_id[bp] * 21 + ch[bp], weights=ms[bp], minlength=nblk * 21)
    n_sev4_bin = np.bincount(b_id[bp & (maxsev.ravel() >= 4)] * 21 + ch[bp & (maxsev.ravel() >= 4)],
                             minlength=nblk * 21)
    n_sev2_bin = np.bincount(b_id[bp & (maxsev.ravel() == 2)] * 21 + ch[bp & (maxsev.ravel() == 2)],
                             minlength=nblk * 21)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_bin = np.where(n_burn_bin > 0, sum_ms_bin / n_burn_bin, np.nan)
    bb, bi = np.divmod(np.arange(nblk * 21), 21)
    o = pd.DataFrame({"block_id": bb, "bin": bi, "n_pix": n_pix_bin,
                      "n_burnt": n_burn_bin, "n_sev4": n_sev4_bin,
                      "n_sev2": n_sev2_bin, "mean_sev": mean_bin})
    o = o[(o.n_burnt >= 5) & (o.n_pix >= 20) & o.mean_sev.notna()].reset_index(drop=True)
    return o

bid3, nblk3, _ = make_bid(BLOCK_PX[PRIMARY_BK])
log(f"3-km blocks: {nblk3:,} total")
obs3 = obs_table(bid3, nblk3, BLOCK_PX[PRIMARY_BK])
log(f"block x bin observations (>=5 burnt, >=20 px): {len(obs3):,}")

# =============================================================================
# 2b. PART 0 — CHRI CATEGORY COMPARISON (headline: mean FESM severity per bin)
# =============================================================================
log("Part 0: CHRI category comparison ...")
SCHEMES = {"3-bin": [(2, 11), (12, 17), (18, 20)],
           "4-bin": [(2, 9), (10, 14), (15, 17), (18, 20)]}
cat_rows = []; pair_rows = []; cat_kw = {}
bp_f0 = bp_frame.ravel()
ch0 = chri.ravel()[bp_f0]
ms0 = maxsev.ravel()[bp_f0].astype(np.float64)
bid_v = obs3["block_id"].to_numpy()
mv_v = obs3["mean_sev"].to_numpy()
ublocks, uinv = np.unique(bid_v, return_inverse=True)
for scheme, edges in SCHEMES.items():
    labels = [f"{lo}-{hi}" for lo, hi in edges]
    hi_ci = len(labels) - 1
    bin2cat = {b: ci for ci, (lo, hi) in enumerate(edges) for b in range(lo, hi + 1)}
    ocat = obs3["bin"].map(bin2cat).to_numpy()
    # --- descriptive pixel-weighted means (burnt frame) ---
    start = len(cat_rows)
    for ci, (lo, hi) in enumerate(edges):
        m = (ch0 >= lo) & (ch0 <= hi)
        sv = ms0[m]
        cat_rows.append(dict(scheme=scheme, category=f"{lo}-{hi}",
                             lo=lo, hi=hi, n_px_burnt=int(m.sum()),
                             mean_sev=round(float(sv.mean()), 4),
                             median_sev=round(float(np.median(sv)), 4),
                             q25=round(float(np.percentile(sv, 25)), 3),
                             q75=round(float(np.percentile(sv, 75)), 3),
                             pct_sev_ge4=round(float((sv >= 4).mean()) * 100, 1)))
    # --- honest block-level means + block-bootstrap CIs (block x bin obs) ---
    reps_c = np.empty((1000, len(labels)))
    for r in range(1000):
        sel = RNG.integers(0, ublocks.size, ublocks.size)
        w = np.bincount(sel, minlength=ublocks.size)[uinv]
        for ci in range(len(labels)):
            mm = ocat == ci
            reps_c[r, ci] = np.sum(w[mm] * mv_v[mm]) / max(np.sum(w[mm]), 1e-9)
    for ci in range(len(labels)):
        v = mv_v[ocat == ci]
        cat_rows[start + ci].update(dict(
            n_blockbin_obs=int(v.size),
            n_blocks=int(len(np.unique(bid_v[ocat == ci]))),
            mean_blockbin_sev=round(float(v.mean()), 4),
            median_blockbin_sev=round(float(np.median(v)), 4),
            ci95_lo=round(float(np.percentile(reps_c[:, ci], 2.5)), 4),
            ci95_hi=round(float(np.percentile(reps_c[:, ci], 97.5)), 4)))
    # --- Kruskal-Wallis across categories (block x bin obs) ---
    gvs = [mv_v[ocat == ci] for ci in range(len(labels)) if (ocat == ci).sum() >= 5]
    kw = stats.kruskal(*gvs)
    cat_kw[scheme] = dict(chi2=round(float(kw.statistic), 1), p=float(kw.pvalue))
    log(f"  {scheme}: KW chi2={kw.statistic:.1f}, p={fmt_p(kw.pvalue)}")
    # --- pairwise: high category (18-20) vs each other ---
    mH = ocat == hi_ci
    for ci in range(len(labels) - 1):
        mX = ocat == ci
        hv = mv_v[mH]; xv = mv_v[mX]
        U = stats.mannwhitneyu(xv, hv, alternative="two-sided").statistic
        A = U / (len(xv) * len(hv))
        md = float(np.median(hv) - np.median(xv))
        bdiff = np.empty(500)
        for r in range(500):
            sel = RNG.integers(0, ublocks.size, ublocks.size)
            w = np.bincount(sel, minlength=ublocks.size)[uinv]
            sH = np.sum(w[mH] * mv_v[mH]); nH = np.sum(w[mH])
            sX = np.sum(w[mX] * mv_v[mX]); nX = np.sum(w[mX])
            bdiff[r] = sH / max(nH, 1e-9) - sX / max(nX, 1e-9)
        # within-block paired: first collapse to ONE mean per block x category
        # (obs rows are block x CHRI-bin; merging them directly would give
        #  many-to-many pairs within a block and inflate n)
        dfH = (pd.DataFrame({"block_id": bid_v[mH], "sev": mv_v[mH]})
               .groupby("block_id")["sev"].mean().rename("sH"))
        dfX = (pd.DataFrame({"block_id": bid_v[mX], "sev": mv_v[mX]})
               .groupby("block_id")["sev"].mean().rename("sX"))
        jn = pd.concat([dfH, dfX], axis=1).dropna()
        d = jn["sH"].to_numpy() - jn["sX"].to_numpy()
        wr = stats.wilcoxon(d) if d.size >= 10 else None
        pair_rows.append(dict(scheme=scheme, high=labels[hi_ci],
                              compared_with=labels[ci],
                              n_blocks_paired=int(jn.shape[0]),
                              paired_median_delta=round(float(np.median(d)), 4) if d.size else None,
                              paired_pct_negative=round(float((d < 0).mean()) * 100, 1) if d.size else None,
                              paired_wilcoxon_p=fmt_p(wr.pvalue) if wr else None,
                              two_sample_VD_A=round(float(A), 4),
                              median_diff=round(md, 4),
                              mean_diff_ci_lo=round(float(np.percentile(bdiff, 2.5)), 4),
                              mean_diff_ci_hi=round(float(np.percentile(bdiff, 97.5)), 4)))
        log(f"  {scheme}: {labels[hi_ci]} vs {labels[ci]}: paired Δ={np.median(d):+.3f} "
            f"({(d<0).mean()*100:.0f}% neg, n={d.size}); MWU A={A:.3f}")
cat_df = pd.DataFrame(cat_rows)
pair_df = pd.DataFrame(pair_rows)
cat_df.to_csv(f"{OUT}/a4_chri_category_comparison.csv", index=False)
pair_df.to_csv(f"{OUT}/a4_category_pairwise_vs_18_20.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (scheme, edges) in zip(axes, SCHEMES.items()):
    labs = [f"{lo}-{hi}" for lo, hi in edges]
    sub = cat_df[cat_df.scheme == scheme].set_index("category").loc[labs]
    x = np.arange(len(labs))
    cols = ["#9ecae1", "#41ab5d", "#B2182B", "#7a0177"][:len(labs)]
    ax.bar(x - 0.18, sub.mean_sev, width=0.34, color=cols, alpha=0.45,
           label="pixel-weighted mean (descriptive)")
    ax.errorbar(x + 0.18, sub.mean_blockbin_sev,
                yerr=yerr_of(sub.mean_blockbin_sev, sub.ci95_lo, sub.ci95_hi,
                             f"cat {scheme}"),
                fmt="o", color="#252525", ms=6, capsize=4,
                label="block×category mean ± 95% CI (honest n)")
    for xi, (bb, nn) in enumerate(zip(sub.mean_blockbin_sev, sub.n_blockbin_obs)):
        ax.text(xi + 0.18, bb + 0.04, f"n={nn:,}", ha="center", fontsize=8)
    ax.set_xticks(x, labs)
    ax.set_xlabel("CHRI category"); ax.set_ylabel("mean FESM max-severity (burnt)")
    ax.set_title(f"{scheme}: severity by CHRI category\nKW χ² = {cat_kw[scheme]['chi2']:,.0f}, "
                 f"p = {fmt_p(cat_kw[scheme]['p'])}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_category_means.png", dpi=160); plt.close(fig)
log("  saved a4_chri_category_comparison.csv + fig_a4_category_means.png")

# =============================================================================
# 3. PART 1 — DOSE-RESPONSE (block-level, honest n)
# =============================================================================
log("Part 1: dose-response by CHRI bin ...")
bins = sorted(obs3["bin"].unique())
rows = []
for b in bins:
    g = obs3[obs3["bin"] == b]
    rows.append(dict(bin=int(b), n_obs=len(g), n_blocks=int(g.block_id.nunique()),
                     total_pix=int(g.n_pix.sum()), total_burnt=int(g.n_burnt.sum()),
                     median_block_mean_sev=round(float(g.mean_sev.median()), 3),
                     mean_block_mean_sev=round(float(g.mean_sev.mean()), 3),
                     q25=round(float(g.mean_sev.quantile(.25)), 3),
                     q75=round(float(g.mean_sev.quantile(.75)), 3)))
dose = pd.DataFrame(rows)

# block-bootstrap CI for each bin's MEAN (multiplicity replication over blocks)
ranks, obs_rank = np.unique(obs3.block_id.values, return_inverse=True)
nb_r = len(ranks)
mv = obs3.mean_sev.values; bv = obs3.bin.values
reps = np.empty((1000, len(bins)))
bin_idx = {b: np.where(bv == b)[0] for b in bins}
for r in range(1000):
    sel = RNG.integers(0, nb_r, nb_r)
    mult = np.bincount(sel, minlength=nb_r)
    w = mult[obs_rank]
    for j, b in enumerate(bins):
        ix = bin_idx[b]
        reps[r, j] = np.sum(w[ix] * mv[ix]) / max(np.sum(w[ix]), 1e-9)
for j, b in enumerate(bins):
    dose.loc[dose["bin"] == b, "mean_ci95_lo"] = np.round(np.percentile(reps[:, j], 2.5), 3)
    dose.loc[dose["bin"] == b, "mean_ci95_hi"] = np.round(np.percentile(reps[:, j], 97.5), 3)
dose.to_csv(f"{OUT}/a4_dose_response_3km.csv", index=False)

# monotonicity: spearman of bin vs bin-median severity
mono = stats.spearmanr(dose["bin"], dose.median_block_mean_sev)
log(f"  dose-response monotonicity: spearman(bin, median sev) = {mono.statistic:.3f} (p={fmt_p(mono.pvalue)})")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.errorbar(dose["bin"], dose.mean_block_mean_sev,
            yerr=yerr_of(dose.mean_block_mean_sev, dose.mean_ci95_lo,
                         dose.mean_ci95_hi, "dose-response"),
            fmt="o-", color="#B2182B", ms=5, capsize=3, label="mean block×bin severity")
ax.plot(dose["bin"], dose.median_block_mean_sev, "s--", color="#2C7BB6", ms=4,
        label="median block×bin severity")
ax.axvline(18, ls=":", c="k", lw=1.2)
ax.text(18.1, ax.get_ylim()[0], "CHRI = 18", fontsize=9)
ax.set_xlabel("CHRI (integer decile-pair score, 2–20)")
ax.set_ylabel("mean max-severity of burnt pixels (FESM class)")
ax.set_title("Dose–response: burn severity vs CHRI (3-km block×bin observations, honest n)")
ax.set_xticks(range(2, 21))
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_dose_response_3km.png", dpi=160); plt.close(fig)
log(f"  bin 2 median sev = {dose[dose['bin']==2].median_block_mean_sev.iloc[0]:.3f}; "
    f"bin 20 = {dose[dose['bin']==20].median_block_mean_sev.iloc[0]:.3f}")

# =============================================================================
# 4. PART 2 — WITHIN-BLOCK (FIXED-EFFECTS) DOSE-RESPONSE + SLOPE
# =============================================================================
log("Part 2: within-block fixed-effects curve (3-km blocks) ...")
b_pf = bid3.ravel()[bp_frame.ravel()]
ch_f = chri.ravel()[bp_frame.ravel()].astype(np.float64)
ms_f = maxsev.ravel()[bp_frame.ravel()].astype(np.float64)
n_b = np.bincount(b_pf, minlength=nblk3)
m_ch = np.bincount(b_pf, weights=ch_f, minlength=nblk3) / np.maximum(n_b, 1)
m_ms = np.bincount(b_pf, weights=ms_f, minlength=nblk3) / np.maximum(n_b, 1)
ch_dm = ch_f - m_ch[b_pf]
ms_dm = ms_f - m_ms[b_pf]
ok_blocks = n_b >= 30
log(f"  burnt-frame px = {ch_f.size:,}; blocks with >=30 burnt px = {int(ok_blocks.sum()):,}")

def fe_ols(X, y, clusters, nclusters):
    """OLS with cluster-robust (by cluster) covariance. No intercept column."""
    XtX = X.T @ X
    beta = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ beta
    S = np.zeros((X.shape[1], nclusters))
    for j in range(X.shape[1]):
        S[j] = np.bincount(clusters, weights=X[:, j] * e, minlength=nclusters)
    meat = S @ S.T
    G, N, k = nclusters, X.shape[0], X.shape[1]
    V = np.linalg.solve(XtX, meat @ np.linalg.inv(XtX)) * (G / (G - 1)) * ((N - 1) / (N - k))
    se = np.sqrt(np.diag(V))
    return beta, se, e

# linear FE slope
X1 = ch_dm[:, None]
b1, se1, _ = fe_ols(X1, ms_dm, b_pf, nblk3)
t1 = b1[0] / se1[0]; p1 = 2 * stats.norm.sf(abs(t1))
log(f"  FE linear slope: {b1[0]:+.4f} sev units per +1 CHRI (cluster SE {se1[0]:.4f}, p={fmt_p(p1)})")

# linear + quadratic FE
X2 = np.column_stack([ch_dm, ch_dm ** 2])
b2, se2, _ = fe_ols(X2, ms_dm, b_pf, nblk3)
log(f"  FE quadratic: lin {b2[0]:+.4f} (SE {se2[0]:.4f}), quad {b2[1]:+.5f} (SE {se2[1]:.5f})")

# binned FE curve (width 1.0 in demeaned CHRI) + block-bootstrap CI
BINW = 1.0
chdm_bin = np.floor(ch_dm / BINW).astype(np.int32)
lo_b, hi_b = int(chdm_bin.min()), int(chdm_bin.max())
nbins_fe = hi_b - lo_b + 1
cell_key = (b_pf.astype(np.int64) * nbins_fe) + (chdm_bin - lo_b)
uniq_key, inv = np.unique(cell_key, return_inverse=True)
cell_bid = (uniq_key // nbins_fe).astype(np.int64)
cell_bin = (uniq_key % nbins_fe)
cell_n = np.bincount(inv, minlength=uniq_key.size).astype(np.float64)
cell_s = np.bincount(inv, weights=ms_dm, minlength=uniq_key.size)
with np.errstate(invalid="ignore", divide="ignore"):
    cell_mean = np.where(cell_n > 0, cell_s / cell_n, np.nan)
fe_rows = []
for j in range(nbins_fe):
    m = cell_bin == j
    cn = cell_n[m]; cs = cell_s[m]
    tot_n = cn.sum()
    if (tot_n < 200) or ((cn > 0).sum() < 10):   # need >=10 blocks for an honest CI
        continue
    fe_rows.append(dict(bin_j=int(j),
                        demeaned_chri_lo=round(lo_b + j * BINW, 1),
                        demeaned_chri_hi=round(lo_b + (j + 1) * BINW, 1),
                        n_px=int(tot_n), n_blocks=int((cn > 0).sum()),
                        mean_demeaned_sev=round(float(np.nansum(cs) / tot_n), 4)))
fe_tab = pd.DataFrame(fe_rows)
# bootstrap CI per FE bin (multiplicity over blocks). NOTE: index cells by the
# ORIGINAL bin number (bin_j), not by fe_tab row position — tail bins may have
# been filtered out above, so row index != bin index.
reps_fe = np.empty((1000, len(fe_tab)))
for r in range(1000):
    sel = RNG.integers(0, nblk3, nblk3)
    mult = np.bincount(sel, minlength=nblk3)
    wcell = mult[cell_bid]
    for col, (_, row) in enumerate(fe_tab.iterrows()):
        m = (cell_bin == int(row["bin_j"]))
        num = np.sum(wcell[m] * cell_s[m]); den = np.sum(wcell[m] * cell_n[m])
        reps_fe[r, col] = num / max(den, 1e-9)
fe_tab["ci95_lo"] = np.round(np.percentile(reps_fe, 2.5, axis=0), 4)
fe_tab["ci95_hi"] = np.round(np.percentile(reps_fe, 97.5, axis=0), 4)
fe_tab.to_csv(f"{OUT}/a4_withinblock_fe_curve_3km.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
mid = (fe_tab.demeaned_chri_lo + fe_tab.demeaned_chri_hi) / 2
ax.errorbar(mid, fe_tab.mean_demeaned_sev,
            yerr=yerr_of(fe_tab.mean_demeaned_sev, fe_tab.ci95_lo,
                         fe_tab.ci95_hi, "FE curve"),
            fmt="o-", color="#7fcdbb", ms=5, capsize=3)
ax.axhline(0, c="k", lw=0.8); ax.axvline(0, ls=":", c="grey")
ax.set_xlabel("CHRI − block mean CHRI (within 3-km block)")
ax.set_ylabel("max-severity − block mean (within block)")
ax.set_title("Within-block (fixed-effects) dose–response\nburnt pixels, 3-km blocks")
ax.grid(alpha=0.3)
ax = axes[1]
ax.hist(ms_dm, bins=60, color="#2C7BB6", alpha=0.75, density=True)
ax.axvline(0, c="k", lw=1)
ax.set_xlabel("demeaned max-severity"); ax.set_ylabel("density")
ax.set_title("Within-block severity residuals (FE frame)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_withinblock_fe_3km.png", dpi=160); plt.close(fig)
log(f"  FE curve bins: {len(fe_tab)}; slope range check done")

# =============================================================================
# 5. PART 3 — THRESHOLD SCAN (c = 12..20)
# =============================================================================
log("Part 3: threshold scan ...")
ch_flat = chri.ravel()
ms_flat = maxsev.ravel().astype(np.float64)
bp_flat = bp_frame.ravel()
b_flat = bid3.ravel()
scan_rows = []
delta_by_c = {}
for c in CUTOFFS:
    g_hi = bp_flat & (ch_flat >= c)
    g_lo = bp_flat & (ch_flat < c)
    b_hi, b_lo = b_flat[g_hi], b_flat[g_lo]
    n_hi = np.bincount(b_hi, minlength=nblk3)
    s_hi = np.bincount(b_hi, weights=ms_flat[g_hi], minlength=nblk3)
    n_lo = np.bincount(b_lo, minlength=nblk3)
    s_lo = np.bincount(b_lo, weights=ms_flat[g_lo], minlength=nblk3)
    ok = (n_hi >= 5) & (n_lo >= 5)
    delta = np.where(ok, s_hi / np.maximum(n_hi, 1) - s_lo / np.maximum(n_lo, 1), np.nan)[ok]
    delta_by_c[c] = delta
    med = float(np.median(delta)) if delta.size else np.nan
    boot = np.empty(1000)
    if delta.size:
        for r in range(1000):
            i = RNG.integers(0, delta.size, delta.size)
            boot[r] = np.median(delta[i])
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if delta.size else [np.nan, np.nan]
    w = stats.wilcoxon(delta) if delta.size >= 10 else None
    # two-sample VD A on block x bin obs: bins >= c vs 2..6
    hi_o = obs3[obs3["bin"] >= c]; lo_o = obs3[obs3["bin"] <= 6]
    A = np.nan; A_ci = [np.nan, np.nan]; med_diff = np.nan; md_ci = [np.nan, np.nan]
    if len(hi_o) >= 10 and len(lo_o) >= 10:
        lv = lo_o.mean_sev.values; hv = hi_o.mean_sev.values
        U = stats.mannwhitneyu(lv, hv, alternative="two-sided").statistic
        A = U / (lv.size * hv.size)
        med_diff = float(np.median(hv) - np.median(lv))
        ranks2, orank2 = np.unique(obs3.block_id.values, return_inverse=True)
        n_r2 = len(ranks2)
        allmv = obs3.mean_sev.values; allbin = obs3.bin.values
        hi_m = allbin >= c; lo_m = allbin <= 6
        hi_r = orank2[hi_m]; lo_r = orank2[lo_m]
        hi_v = allmv[hi_m]; lo_v = allmv[lo_m]
        bA = np.empty(500); bmd = np.empty(500)
        for r in range(500):
            sel = RNG.integers(0, n_r2, n_r2)
            mult = np.bincount(sel, minlength=n_r2)
            H_ = np.repeat(hi_v, mult[hi_r]); L_ = np.repeat(lo_v, mult[lo_r])
            bmd[r] = np.median(H_) - np.median(L_)
            try:
                bA[r] = stats.mannwhitneyu(L_, H_, alternative="two-sided").statistic / (L_.size * H_.size)
            except Exception:
                bA[r] = np.nan
        A_ci = [float(np.nanpercentile(bA, 2.5)), float(np.nanpercentile(bA, 97.5))]
        md_ci = [float(np.nanpercentile(bmd, 2.5)), float(np.nanpercentile(bmd, 97.5))]
    scan_rows.append(dict(cutoff=c, paired_blocks=int(ok.sum()),
                          paired_median_delta=round(med, 4) if np.isfinite(med) else None,
                          paired_delta_ci_lo=round(ci[0], 4), paired_delta_ci_hi=round(ci[1], 4),
                          paired_pct_negative=round(float((delta < 0).mean()) * 100, 1) if delta.size else None,
                          paired_wilcoxon_p=fmt_p(w.pvalue) if w else None,
                          VD_A=round(float(A), 4) if np.isfinite(A) else None,
                          VD_A_ci_lo=round(A_ci[0], 4), VD_A_ci_hi=round(A_ci[1], 4),
                          median_diff_hi_lo=round(med_diff, 4) if np.isfinite(med_diff) else None,
                          median_diff_ci_lo=round(md_ci[0], 4), median_diff_ci_hi=round(md_ci[1], 4)))
    log(f"  c={c}: paired Δ={med:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({(delta<0).mean()*100:.1f}% neg, n={ok.sum()}); VD A={A:.3f}")
scan = pd.DataFrame(scan_rows)
scan.to_csv(f"{OUT}/a4_threshold_scan_3km.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
ax = axes[0]
ax.errorbar(scan.cutoff, scan.paired_median_delta,
            yerr=yerr_of(scan.paired_median_delta, scan.paired_delta_ci_lo,
                         scan.paired_delta_ci_hi, "scan paired"),
            fmt="o-", color="#B2182B", capsize=3)
ax.axhline(0, c="k", lw=0.8); ax.axvline(18, ls=":", c="k")
ax.set_xlabel("cutoff c"); ax.set_ylabel("within-block paired Δ (≥c − <c)")
ax.set_title("Paired severity reduction vs cutoff\n(3-km blocks)")
ax = axes[1]
ax.errorbar(scan.cutoff, scan.VD_A,
            yerr=yerr_of(scan.VD_A, scan.VD_A_ci_lo, scan.VD_A_ci_hi, "scan VD A"),
            fmt="s-", color="#2C7BB6", capsize=3)
ax.axhline(0.5, c="k", lw=0.8, ls="--"); ax.axvline(18, ls=":", c="k")
ax.set_xlabel("cutoff c"); ax.set_ylabel("VD A (bins ≥c vs 2–6)")
ax.set_title("Dominance analysis vs cutoff\n(A > 0.5 ⇒ high-CHRI burns lower)")
ax = axes[2]
ax.plot(scan.cutoff, scan.paired_pct_negative, "o-", color="#6a51a3")
ax.axhline(50, c="k", lw=0.8, ls="--"); ax.axvline(18, ls=":", c="k")
ax.set_xlabel("cutoff c"); ax.set_ylabel("% blocks with Δ < 0")
ax.set_title("Consistency vs cutoff")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_threshold_scan_3km.png", dpi=160); plt.close(fig)

# =============================================================================
# 6. PART 4 — CHANGERPOINT (block-level segmented regression)
# =============================================================================
log("Part 4: changepoint search ...")
blk_ch = np.bincount(bid3.ravel()[analysis_valid.ravel()],
                     weights=chri.ravel()[analysis_valid.ravel()].astype(np.float64),
                     minlength=nblk3)
blk_n  = np.bincount(bid3.ravel()[analysis_valid.ravel()], minlength=nblk3)
blk_ms = np.bincount(bid3.ravel()[bp_frame.ravel()],
                     weights=maxsev.ravel()[bp_frame.ravel()].astype(np.float64),
                     minlength=nblk3)
blk_nb = np.bincount(bid3.ravel()[bp_frame.ravel()], minlength=nblk3)
with np.errstate(invalid="ignore", divide="ignore"):
    chri_mean = np.where(blk_n > 0, blk_ch / blk_n, np.nan)
    sev_mean  = np.where(blk_nb > 0, blk_ms / blk_nb, np.nan)
use = (blk_n >= 100) & (blk_nb >= 30) & np.isfinite(chri_mean) & np.isfinite(sev_mean)
x = chri_mean[use]; y = sev_mean[use]
log(f"  usable blocks: {int(use.sum()):,}")

def seg_sse(x, y, psi):
    H = np.maximum(0.0, x - psi)
    X = np.column_stack([np.ones(x.size), x, H])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), beta

sse_all = np.array([seg_sse(x, y, p)[0] for p in PSI_GRID])
i_best = int(np.argmin(sse_all))
psi_hat = float(PSI_GRID[i_best])
_, beta_hat = seg_sse(x, y, psi_hat)
sse_lin, _ = seg_sse(x, y, 1e9)   # hinge never activates -> linear-only SSE
sst = float(((y - y.mean()) ** 2).sum())
r2_lin = 1 - sse_lin / sst; r2_seg = 1 - sse_all[i_best] / sst
log(f"  psi_hat = {psi_hat:.2f}; R2 lin={r2_lin:.4f} -> seg={r2_seg:.4f}; "
    f"b1={beta_hat[1]:+.4f}, b2={beta_hat[2]:+.4f}")

# block-bootstrap CI for psi_hat (vectorised over grid per replicate)
psi_boot = np.empty(500)
for r in range(500):
    idx = RNG.integers(0, x.size, x.size)
    xb = x[idx]; yb = y[idx]
    Hm = np.maximum(0.0, xb[None, :] - PSI_GRID[:, None])       # (n_psi, n)
    one = np.ones(xb.size)
    s1 = Hm.sum(1); sH2 = (Hm ** 2).sum(1); sxH = Hm @ xb; syH = Hm @ yb
    n = xb.size; sx = xb.sum(); sy = yb.sum(); sx2 = (xb ** 2).sum()
    # normal equations per psi: rows of X = [1, x, H]
    A = np.empty((len(PSI_GRID), 3, 3)); bvec = np.empty((len(PSI_GRID), 3))
    A[:, 0, 0] = n;            A[:, 0, 1] = sx;          A[:, 0, 2] = s1
    A[:, 1, 0] = sx;           A[:, 1, 1] = sx2;         A[:, 1, 2] = sxH
    A[:, 2, 0] = s1;           A[:, 2, 1] = sxH;         A[:, 2, 2] = sH2
    bvec[:, 0] = sy;           bvec[:, 1] = (xb * yb).sum(); bvec[:, 2] = syH
    A[:, 0, 0] += 1e-10; A[:, 1, 1] += 1e-10; A[:, 2, 2] += 1e-10
    try:
        betas = np.linalg.solve(A, bvec[:, :, None])[:, :, 0]   # (n_psi, 3)
        sse = np.empty(len(PSI_GRID))
        # residual SSE via identity: SSE = y'y - 2 b'y + b'Ab
        yty = (yb ** 2).sum()
        for j in range(len(PSI_GRID)):
            bj = betas[j]
            sse[j] = yty - 2 * bj @ bvec[j] + bj @ A[j] @ bj
        psi_boot[r] = PSI_GRID[int(np.argmin(sse))]
    except np.linalg.LinAlgError:
        psi_boot[r] = np.nan
psi_ci = [float(np.nanpercentile(psi_boot, 2.5)), float(np.nanpercentile(psi_boot, 97.5))]
log(f"  psi 95% CI = [{psi_ci[0]:.2f}, {psi_ci[1]:.2f}]; 18 inside CI: {psi_ci[0] <= 18 <= psi_ci[1]}")

# figure: binned data + segmented + linear fits
fig, ax = plt.subplots(figsize=(9, 5.5))
qb = np.linspace(np.nanmin(x), np.nanmax(x), 40)
ix = np.digitize(x, qb) - 1
for j in range(len(qb) - 1):
    m = ix == j
    if m.sum() >= 20:
        ax.scatter(x[m], y[m], s=4, alpha=0.15, color="grey")
        ax.scatter(np.mean(x[m]), np.mean(y[m]), s=18, color="#2C7BB6", zorder=3)
xxg = np.linspace(np.nanmin(x), np.nanmax(x), 400)
ax.plot(xxg, beta_hat[0] + beta_hat[1] * xxg + beta_hat[2] * np.maximum(0, xxg - psi_hat),
        color="#B2182B", lw=2, label=f"segmented (ψ̂={psi_hat:.2f})")
ax.plot(xxg, np.polyval(np.polyfit(x, y, 1), xxg),
        color="k", lw=1, ls="--", alpha=0.6, label="linear")
ax.axvline(psi_hat, ls=":", c="#B2182B"); ax.axvline(18, ls=":", c="k")
ax.text(psi_hat + 0.1, ax.get_ylim()[1] * 0.95, f"ψ̂={psi_hat:.1f}", color="#B2182B", fontsize=9)
ax.text(18.1, ax.get_ylim()[1] * 0.88, "CHRI=18", fontsize=9)
ax.set_xlabel("block-mean CHRI (3-km blocks)"); ax.set_ylabel("block-mean max-severity (burnt)")
ax.set_title(f"Changepoint search — ψ̂ = {psi_hat:.2f} "
             f"[95% CI {psi_ci[0]:.1f}–{psi_ci[1]:.1f}], n = {int(use.sum()):,} blocks")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_changepoint_3km.png", dpi=160); plt.close(fig)

# =============================================================================
# 7. PART 5 — OUTCOME MODELS (block x bin GLMs, cluster-robust by block)
# =============================================================================
log("Part 5: outcome models P(sev>=4), P(sev==2) by CHRI bin ...")
o = obs3
_ref_bin = sorted(o["bin"].unique())[0]   # drop-first: avoid const + all-dummies collinearity
Xbin = pd.get_dummies(o["bin"], prefix="bin", dtype=float).drop(columns=[f"bin_{_ref_bin}"])
Xbin = sm.add_constant(Xbin, has_constant="add")   # 'const' + bin dummies (ref bin dropped)
endog4 = np.column_stack([o.n_sev4.values, (o.n_burnt - o.n_sev4).values])
endog2 = np.column_stack([o.n_sev2.values, (o.n_burnt - o.n_sev2).values])
groups = o.block_id.values

glm4 = sm.GLM(endog4, Xbin.values, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
glm2 = sm.GLM(endog2, Xbin.values, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
V4 = glm4.cov_params(); V2 = glm2.cov_params()
b4 = glm4.params; b2_ = glm2.params

def predict_ci(params, V, Xrow):
    eta = Xrow @ params
    p = 1 / (1 + np.exp(-eta))
    var_eta = float(Xrow @ V @ Xrow)
    se_p = p * (1 - p) * np.sqrt(max(var_eta, 0))
    return p, se_p

pred_rows = []
const_idx = list(Xbin.columns).index("const")
for b in sorted(o["bin"].unique()):
    Xr4 = np.zeros(Xbin.values.shape[1]); Xr4[const_idx] = 1
    col = f"bin_{b}"
    if col in Xbin.columns:
        Xr4[list(Xbin.columns).index(col)] = 1
    p4, s4 = predict_ci(b4, V4, Xr4)
    p2, s2 = predict_ci(b2_, V2, Xr4)
    g = o[o["bin"] == b]
    pred_rows.append(dict(bin=int(b), n_obs=len(g), n_burnt=int(g.n_burnt.sum()),
                          p_sev_ge4=round(float(p4), 4), p_sev_ge4_ci_lo=round(float(p4 - 1.96 * s4), 4),
                          p_sev_ge4_ci_hi=round(float(p4 + 1.96 * s4), 4),
                          p_sev_eq2=round(float(p2), 4), p_sev_eq2_ci_lo=round(float(p2 - 1.96 * s2), 4),
                          p_sev_eq2_ci_hi=round(float(p2 + 1.96 * s2), 4),
                          obs_frac_sev_ge4=round(float(g.n_sev4.sum() / g.n_burnt.sum()), 4)))
pred_tab = pd.DataFrame(pred_rows)
pred_tab.to_csv(f"{OUT}/a4_outcome_probs_by_bin_3km.csv", index=False)

# two-group OR: flag(bin >= 18)
flag = (o["bin"] >= 18).astype(float).values
Xg = sm.add_constant(flag.reshape(-1, 1))
glmg4 = sm.GLM(endog4, Xg, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": groups})
glmg2 = sm.GLM(endog2, Xg, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": groups})
or4 = float(np.exp(glmg4.params[1])); _ci4 = np.asarray(glmg4.conf_int())
or4_ci = [float(np.exp(_ci4[1, 0])), float(np.exp(_ci4[1, 1]))]
or2 = float(np.exp(glmg2.params[1])); _ci2 = np.asarray(glmg2.conf_int())
or2_ci = [float(np.exp(_ci2[1, 0])), float(np.exp(_ci2[1, 1]))]
log(f"  OR P(sev>=4 | bin>=18 vs <18) = {or4:.3f} [{or4_ci[0]:.3f},{or4_ci[1]:.3f}]")
log(f"  OR P(sev==2  | bin>=18 vs <18) = {or2:.3f} [{or2_ci[0]:.3f},{or2_ci[1]:.3f}]")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.errorbar(pred_tab["bin"], pred_tab.p_sev_ge4,
            yerr=yerr_of(pred_tab.p_sev_ge4, pred_tab.p_sev_ge4_ci_lo,
                         pred_tab.p_sev_ge4_ci_hi, "P(sev>=4)"),
            fmt="o-", color="#B2182B", capsize=3, label="modelled P(sev ≥ 4)")
ax.plot(pred_tab["bin"], pred_tab.obs_frac_sev_ge4, "s--", color="grey", ms=4, label="observed fraction")
ax.axvline(18, ls=":", c="k")
ax.set_xlabel("CHRI bin"); ax.set_ylabel("P(max-severity ≥ 4 | burnt)")
ax.set_title("Odds of Med-High+ max severity vs CHRI\n(block-clustered, 3-km)")
ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.errorbar(pred_tab["bin"], pred_tab.p_sev_eq2,
            yerr=yerr_of(pred_tab.p_sev_eq2, pred_tab.p_sev_eq2_ci_lo,
                         pred_tab.p_sev_eq2_ci_hi, "P(sev=2)"),
            fmt="o-", color="#2C7BB6", capsize=3, label="modelled P(sev = 2)")
ax.axvline(18, ls=":", c="k")
ax.set_xlabel("CHRI bin"); ax.set_ylabel("P(max-severity = Low | burnt)")
ax.set_title("Odds of Low-only max severity vs CHRI")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_outcome_probs_3km.png", dpi=160); plt.close(fig)

# =============================================================================
# 8. PART 6 — PER-BLOCK SPEARMAN DISTRIBUTION (honest local correlation)
# =============================================================================
log("Part 6: per-block Spearman distribution ...")
order = np.argsort(b_flat[bp_flat], kind="stable")
b_sorted = b_flat[bp_flat][order]
ch_sorted = ch_flat[bp_flat][order].astype(np.float64)
ms_sorted = ms_flat[bp_flat][order]
bounds = np.searchsorted(b_sorted, np.arange(nblk3 + 1))
rhos = []
for k in range(nblk3):
    a, z = bounds[k], bounds[k + 1]
    if z - a >= 30:
        c = ch_sorted[a:z]; s = ms_sorted[a:z]
        if np.std(c) > 1e-9 and np.std(s) > 1e-9:
            rhos.append(stats.spearmanr(c, s).statistic)
rhos = np.array(rhos)
rho_boot = np.empty(1000)
for r in range(1000):
    i = RNG.integers(0, rhos.size, rhos.size)
    rho_boot[r] = rhos[i].mean()
rho_ci = [float(np.percentile(rho_boot, 2.5)), float(np.percentile(rho_boot, 97.5))]
# global block-level rho, recomputed here for self-containment
grho = stats.spearmanr(chri_mean[use], sev_mean[use])
log(f"  within-block rho: mean {rhos.mean():+.3f}, median {np.median(rhos):+.3f}, "
    f"{(rhos<0).mean()*100:.1f}% negative (n={rhos.size:,} blocks)")
log(f"  global block rho: {grho.statistic:+.3f} (n={int(use.sum()):,})")

# =============================================================================
# 9. PART 7 — SENSITIVITIES
# =============================================================================
log("Part 7: sensitivities ...")
sens = {}

def paired_delta_for(bid, nblk, sev_arr, cutoff=18):
    bp = (analysis_valid & ((sev_arr >= 2) & np.isfinite(sev_arr.astype(float)))).ravel()
    b = bid.ravel()[bp]
    ch = chri.ravel()[bp].astype(np.float64)
    sv = sev_arr.ravel()[bp].astype(np.float64)
    n_hi = np.bincount(b[ch >= cutoff], minlength=nblk)
    s_hi = np.bincount(b[ch >= cutoff], weights=sv[ch >= cutoff], minlength=nblk)
    n_lo = np.bincount(b[ch < cutoff], minlength=nblk)
    s_lo = np.bincount(b[ch < cutoff], weights=sv[ch < cutoff], minlength=nblk)
    ok = (n_hi >= 5) & (n_lo >= 5)
    return np.where(ok, s_hi / np.maximum(n_hi, 1) - s_lo / np.maximum(n_lo, 1), np.nan)[ok]

def vd_a_for(obs, hi_bins, lo_bins=(2, 3, 4, 5, 6)):
    hi = obs[obs["bin"] >= hi_bins]; lo = obs[obs["bin"] <= 6] if lo_bins == (2, 3, 4, 5, 6) else obs[obs["bin"].isin(lo_bins)]
    if len(hi) < 10 or len(lo) < 10:
        return np.nan
    lv = lo.mean_sev.values; hv = hi.mean_sev.values
    return float(stats.mannwhitneyu(lv, hv, alternative="two-sided").statistic / (lv.size * hv.size))

# (a) block sizes
for bk in (1, 2, 5):
    bs = BLOCK_PX[bk]
    bid_k, nblk_k, _ = make_bid(bs)
    d = paired_delta_for(bid_k, nblk_k, maxsev)
    med = float(np.median(d))
    boot = np.array([np.median(d[RNG.integers(0, d.size, d.size)]) for _ in range(500)])
    obs_k = obs_table(bid_k, nblk_k, bs)
    A = vd_a_for(obs_k, 18)
    # changepoint point estimate
    blk_n_k = np.bincount(bid_k.ravel()[analysis_valid.ravel()], minlength=nblk_k)
    blk_ch_k = np.bincount(bid_k.ravel()[analysis_valid.ravel()],
                           weights=chri.ravel()[analysis_valid.ravel()].astype(np.float64), minlength=nblk_k)
    bp_k = (analysis_valid & (maxsev >= 2)).ravel()
    blk_nb_k = np.bincount(bid_k.ravel()[bp_k], minlength=nblk_k)
    blk_ms_k = np.bincount(bid_k.ravel()[bp_k], weights=maxsev.ravel()[bp_k].astype(np.float64), minlength=nblk_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_k = np.where(blk_n_k > 0, blk_ch_k / blk_n_k, np.nan)
        sm_k = np.where(blk_nb_k > 0, blk_ms_k / blk_nb_k, np.nan)
    uk = (blk_n_k >= 100) & (blk_nb_k >= 30) & np.isfinite(cm_k) & np.isfinite(sm_k)
    sse_k = np.array([seg_sse(cm_k[uk], sm_k[uk], p)[0] for p in PSI_GRID])
    psi_k = float(PSI_GRID[int(np.argmin(sse_k))])
    sens[f"block_{bk}km"] = dict(paired_median_delta=round(med, 4),
                                 paired_ci=[round(float(np.percentile(boot, 2.5)), 4),
                                            round(float(np.percentile(boot, 97.5)), 4)],
                                 paired_pct_neg=round(float((d < 0).mean()) * 100, 1),
                                 VD_A=round(A, 4) if np.isfinite(A) else None,
                                 psi_hat=psi_k, n_blocks=int(uk.sum()))
    log(f"  {bk} km: paired Δ={med:+.3f}, VD A={A:.3f}, ψ̂={psi_k:.2f}")

# (b) severity metrics (3 km)
for name, arr in [("mean_given_burnt", means_ev.astype(np.float64)),
                  ("last_sev", lastsev.astype(np.float64))]:
    valid_m = np.isfinite(arr) & (arr >= 2)
    frame_m = analysis_valid & valid_m
    bp_m = frame_m.ravel()
    b = bid3.ravel()[bp_m]
    ch = chri.ravel()[bp_m].astype(np.float64)
    sv = arr.ravel()[bp_m]
    n_hi = np.bincount(b[ch >= 18], minlength=nblk3)
    s_hi = np.bincount(b[ch >= 18], weights=sv[ch >= 18], minlength=nblk3)
    n_lo = np.bincount(b[ch < 18], minlength=nblk3)
    s_lo = np.bincount(b[ch < 18], weights=sv[ch < 18], minlength=nblk3)
    ok = (n_hi >= 5) & (n_lo >= 5)
    d = np.where(ok, s_hi / np.maximum(n_hi, 1) - s_lo / np.maximum(n_lo, 1), np.nan)[ok]
    sens[f"metric_{name}"] = dict(paired_median_delta=round(float(np.median(d)), 4) if d.size else None,
                                  paired_pct_neg=round(float((d < 0).mean()) * 100, 1) if d.size else None,
                                  paired_n=int(ok.sum()))
    log(f"  metric {name}: paired Δ={np.median(d):+.3f} ({(d<0).mean()*100:.1f}% neg, n={ok.sum():,})")

# (c) Black Summer only (FESM1920)
bs_valid = (bs1920 != FESM_NODATA)
bs_burnt = bs_valid & (bs1920 >= 2)
bs_frame = analysis_valid & bs_burnt
d_bs = paired_delta_for(bid3, nblk3, bs1920.astype(np.float64))
# obs table with BS severity
av = analysis_valid.ravel(); bps = bs_frame.ravel()
b_id = bid3.ravel()
ch = chri.ravel().astype(np.int32); ms = bs1920.ravel().astype(np.float64)
n_pix_bin = np.bincount(b_id[av] * 21 + ch[av], minlength=nblk3 * 21)
n_burn_bin = np.bincount(b_id[bps] * 21 + ch[bps], minlength=nblk3 * 21)
sum_ms_bin = np.bincount(b_id[bps] * 21 + ch[bps], weights=ms[bps], minlength=nblk3 * 21)
with np.errstate(invalid="ignore", divide="ignore"):
    mean_bin = np.where(n_burn_bin > 0, sum_ms_bin / n_burn_bin, np.nan)
bb, bi = np.divmod(np.arange(nblk3 * 21), 21)
obs_bs = pd.DataFrame({"block_id": bb, "bin": bi, "n_pix": n_pix_bin,
                       "n_burnt": n_burn_bin, "mean_sev": mean_bin})
obs_bs = obs_bs[(obs_bs.n_burnt >= 5) & (obs_bs.n_pix >= 20) & obs_bs.mean_sev.notna()].reset_index(drop=True)
A_bs = vd_a_for(obs_bs, 18)
boot_bs = np.array([np.median(d_bs[RNG.integers(0, d_bs.size, d_bs.size)]) for _ in range(500)])
sens["blacksummer_1920"] = dict(paired_median_delta=round(float(np.median(d_bs)), 4),
                                paired_ci=[round(float(np.percentile(boot_bs, 2.5)), 4),
                                           round(float(np.percentile(boot_bs, 97.5)), 4)],
                                paired_pct_neg=round(float((d_bs < 0).mean()) * 100, 1),
                                VD_A=round(float(A_bs), 4) if np.isfinite(A_bs) else None,
                                n_paired=int(d_bs.size))
log(f"  Black-Summer only: paired Δ={np.median(d_bs):+.3f} ({(d_bs<0).mean()*100:.1f}% neg), VD A={A_bs:.3f}")

# (d) vegForm stratification of the paired contrast (3 km, c=18)
vf_flat = veg.ravel()
key_vf = (bid3.ravel().astype(np.int64) * 16 + vf_flat)
use_vf = bp_frame.ravel() & (vf_flat > 0)
b_vf = key_vf[use_vf]
ch_vf = ch_flat[use_vf]
ms_vf = ms_flat[use_vf]
n_hi_v = np.bincount(b_vf[ch_vf >= 18], minlength=key_vf.max() + 1)
s_hi_v = np.bincount(b_vf[ch_vf >= 18], weights=ms_vf[ch_vf >= 18], minlength=key_vf.max() + 1)
n_lo_v = np.bincount(b_vf[ch_vf < 18], minlength=key_vf.max() + 1)
s_lo_v = np.bincount(b_vf[ch_vf < 18], weights=ms_vf[ch_vf < 18], minlength=key_vf.max() + 1)
ok_v = (n_hi_v >= 5) & (n_lo_v >= 5)
delta_v = np.where(ok_v, s_hi_v / np.maximum(n_hi_v, 1) - s_lo_v / np.maximum(n_lo_v, 1), np.nan)
cellid_v = np.where(ok_v, np.arange(ok_v.size), -1)
vf_rows = []
for v in range(1, 13):
    base = np.arange(1, 13) * 0 + v   # placeholder
    sel = ok_v & ((np.arange(ok_v.size) % 16) == v)
    if sel.sum() >= 10:
        d = delta_v[sel]
        blk_ids = np.arange(ok_v.size)[sel] // 16
        vf_rows.append(dict(vegform=v, n_cells=int(sel.sum()),
                            n_blocks=int(len(np.unique(blk_ids))),
                            median_delta=round(float(np.median(d)), 4),
                            pct_negative=round(float((d < 0).mean()) * 100, 1)))
vf_tab = pd.DataFrame(vf_rows)
vf_tab.to_csv(f"{OUT}/a4_paired_delta_by_vegform_3km.csv", index=False)
sens["vegform_paired"] = vf_rows
log(f"  vegForm-stratified paired Δ: {len(vf_tab)} forms with >=10 cells")

# =============================================================================
# 10. PART 8 — ANOMALY MAP (within-block demeaned max severity)
# =============================================================================
log("Part 8: severity-anomaly raster ...")
anom = np.full((H, W), np.nan, dtype=np.float32)
anom.ravel()[bp_frame.ravel()] = (ms_f - m_ms[bid3.ravel()[bp_frame.ravel()]]).astype(np.float32)
drv = gdal.GetDriverByName("GTiff")
dst = drv.Create(f"{OUT}/a4_severity_anomaly_3km.tif", W, H, 1, gdal.GDT_Float32,
                 options=["COMPRESS=DEFLATE", "TILED=YES"])
dst.SetGeoTransform(gt); dst.SetProjection(proj)
dst.GetRasterBand(1).WriteArray(anom)
dst.GetRasterBand(1).SetNoDataValue(np.nan)
dst.FlushCache(); dst = None
log("  saved a4_severity_anomaly_3km.tif")

# quicklook PNG (masked, diverging colormap)
fin = anom[np.isfinite(anom)]
lim = float(np.percentile(np.abs(fin), 98))
fig, ax = plt.subplots(figsize=(10, 12))
im = ax.imshow(np.ma.masked_invalid(anom), cmap="RdBu_r", vmin=-lim, vmax=lim,
               interpolation="nearest")
ax.set_axis_off()
ax.set_title(f"Within-block severity anomaly (3-km blocks)\nred = burnt HIGHER than local mean, "
             f"blue = LOWER;  limits ±{lim:.2f} class units")
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label("max-severity − block mean")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_a4_severity_anomaly_quicklook.png", dpi=110); plt.close(fig)

# =============================================================================
# 11. SUMMARY
# =============================================================================
log("Writing summary ...")
summary = dict(
    frame=dict(analysis_valid_px=int(analysis_valid.sum()), burnt_px=int(bp_frame.sum()),
               blocks_3km=nblk3, blockbin_obs=int(len(obs3))),
    dose_response=dict(mono_spearman=float(mono.statistic), mono_p=float(mono.pvalue),
                       bin2_median=float(dose[dose["bin"] == 2].median_block_mean_sev.iloc[0]),
                       bin18_20_median=float(dose[dose["bin"] >= 18].median_block_mean_sev.median())),
    fe_slope=dict(linear=round(float(b1[0]), 4), linear_se=round(float(se1[0]), 4),
                  linear_p=float(p1), quad=round(float(b2[1]), 5), quad_se=round(float(se2[1]), 5)),
    threshold_scan=scan_rows,
    changepoint=dict(psi_hat=psi_hat, psi_ci=psi_ci, r2_lin=round(r2_lin, 4),
                     r2_seg=round(r2_seg, 4), b1=round(float(beta_hat[1]), 4),
                     b2=round(float(beta_hat[2]), 4), n_blocks=int(use.sum())),
    outcome_or=dict(sev_ge4=dict(OR=round(or4, 3), ci=[round(or4_ci[0], 3), round(or4_ci[1], 3)]),
                    sev_eq2=dict(OR=round(or2, 3), ci=[round(or2_ci[0], 3), round(or2_ci[1], 3)])),
    within_block_spearman=dict(mean=round(float(rhos.mean()), 4),
                               median=round(float(np.median(rhos)), 4),
                               pct_negative=round(float((rhos < 0).mean()) * 100, 1),
                               ci_mean=[round(rho_ci[0], 4), round(rho_ci[1], 4)],
                               n_blocks=int(rhos.size),
                               global_block_rho=round(float(grho.statistic), 4),
                               global_block_rho_n=int(use.sum())),
    sensitivities=sens,
    cat_comparison=dict(rows=cat_rows, pairwise=pair_rows, kruskal=cat_kw))
json.dump(summary, open(f"{OUT}/a4_summary.json", "w"), indent=2, default=str)

c18 = scan[scan.cutoff == 18].iloc[0]
lines = []
lines.append("# A4 — Threshold confirmation: CHRI ≥ 18 and lower burn severity\n")
lines.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} on the PC. RNG seed 20261208. "
             "Frame identical to A3 (max FESM severity across 7 seasons; 3-km primary blocks)._ \n")
lines.append("## Why not just report ρ?\n")
lines.append("The global block-level Spearman (ρ ≈ −0.10) pools the whole CHRI range 2–20, "
             "most of which is flat; it dilutes the upper-tail effect the refugia claim is "
             "about. A4 aligns the statistics with the claim (threshold-aligned effect sizes, "
             "honest block-level n, place-controlled designs).\n")
lines.append("## 0. CHRI category comparison (headline table)\n")
lines.append(cat_df[["scheme", "category", "n_px_burnt", "mean_sev", "median_sev",
                     "n_blockbin_obs", "mean_blockbin_sev", "ci95_lo", "ci95_hi",
                     "pct_sev_ge4"]].to_markdown(index=False) + "\n")
for scheme in SCHEMES:
    lines.append(f"{scheme}: Kruskal–Wallis on block×category means "
                 f"χ² = {cat_kw[scheme]['chi2']:,.1f}, p = {fmt_p(cat_kw[scheme]['p'])}.\n")
lines.append("Pairwise vs the 18–20 (current-refugia) category — block-bootstrap mean-"
             "difference CIs and within-block paired Wilcoxon:\n")
lines.append(pair_df.to_markdown(index=False) + "\n")
_c3 = cat_df[cat_df.scheme == "3-bin"].set_index("category")
lines.append(f"Headline (3-bin): mean max-severity falls from {_c3.loc['2-11', 'mean_sev']:.3f} "
             f"(CHRI 2–11) through {_c3.loc['12-17', 'mean_sev']:.3f} (12–17) to "
             f"{_c3.loc['18-20', 'mean_sev']:.3f} (18–20, current refugia); the block-level "
             "column is the honest-n version of the same comparison.\n")
lines.append("## 1. Dose–response (block×bin, honest n)\n")
lines.append(dose[["bin", "n_obs", "median_block_mean_sev", "mean_block_mean_sev",
                   "mean_ci95_lo", "mean_ci95_hi"]].to_markdown(index=False) + "\n")
lines.append(f"Monotonicity: Spearman(bin, median severity) = {mono.statistic:.3f} "
             f"(p = {fmt_p(mono.pvalue)}). Median block-bin severity falls from "
             f"{dose[dose['bin']==2].median_block_mean_sev.iloc[0]:.2f} (CHRI 2) to "
             f"{dose[dose['bin']==18].median_block_mean_sev.iloc[0]:.2f} (CHRI 18) to "
             f"{dose[dose['bin']==20].median_block_mean_sev.iloc[0]:.2f} (CHRI 20).\n")
lines.append("## 2. Within-block fixed-effects slope (place-controlled)\n")
lines.append(f"Demeaning CHRI and severity inside 3-km blocks absorbs geology/soil/aspect/"
             f"climate at the block scale. FE slope = **{b1[0]:+.4f}** severity class units "
             f"per +1 CHRI (block-clustered SE {se1[0]:.4f}, p = {fmt_p(p1)}); quadratic term "
             f"{b2[1]:+.5f} (SE {se2[1]:.5f}) — i.e. within the same place, higher CHRI burns "
             "lower, and the binned curve (`fig_a4_withinblock_fe_3km.png`) shows where it bites.\n")
lines.append("## 3. Threshold scan (is 18 special?)\n")
lines.append(scan.to_markdown(index=False) + "\n")
lines.append(f"At the published cutoff c = 18: paired Δ = {c18.paired_median_delta:+.3f} "
             f"[{c18.paired_delta_ci_lo:+.3f}, {c18.paired_delta_ci_hi:+.3f}], "
             f"{c18.paired_pct_negative:.1f}% of blocks negative (n = {c18.paired_blocks:,}), "
             f"VD A = {c18.VD_A:.3f} [{c18.VD_A_ci_lo:.3f}, {c18.VD_A_ci_hi:.3f}].\n")
lines.append("## 4. Changepoint\n")
lines.append(f"Segmented regression on {int(use.sum()):,} usable blocks: **ψ̂ = {psi_hat:.2f}** "
             f"(95% CI {psi_ci[0]:.2f}–{psi_ci[1]:.2f}); R² rises {r2_lin:.4f} → {r2_seg:.4f} "
             f"adding the hinge; slopes below/above: {beta_hat[1]:+.4f} / "
             f"{beta_hat[1]+beta_hat[2]:+.4f} per CHRI unit.\n")
if psi_ci[0] <= 18 <= psi_ci[1]:
    lines.append("18 lies inside the bootstrap CI — the data are consistent with a breakpoint "
                 "at the published cutoff.\n")
else:
    lines.append("**Honest note:** 18 is not inside the bootstrap CI, and the single-hinge fit "
                 "is weak (ΔR² = {:.4f}): the block-level CHRI–severity relationship is graded, "
                 "not a step. We do NOT claim a data-detected breakpoint at 18 — the threshold "
                 "evidence is the upper-tail contrasts and the category comparison (sections 0 "
                 "and 3), not a changepoint.\n".format(r2_seg - r2_lin))
lines.append("## 5. Outcome models (block-clustered logistic, block×bin)\n")
lines.append(f"- OR for P(max-sev ≥ 4 | bin ≥ 18 vs < 18) = **{or4:.3f}** "
             f"[{or4_ci[0]:.3f}–{or4_ci[1]:.3f}]")
lines.append(f"- OR for P(max-sev = Low | bin ≥ 18 vs < 18) = **{or2:.3f}** "
             f"[{or2_ci[0]:.3f}–{or2_ci[1]:.3f}]")
lines.append("- Predicted probabilities by bin: `a4_outcome_probs_by_bin_3km.csv`, "
             "`fig_a4_outcome_probs_3km.png`.\n")
lines.append("## 6. Within-block Spearman distribution\n")
lines.append(f"Per-block ρ (≥30 burnt px): mean {rhos.mean():+.3f} "
             f"[{rho_ci[0]:+.3f}, {rho_ci[1]:+.3f}], median {np.median(rhos):+.3f}, "
             f"{(rhos<0).mean()*100:.1f}% of {rhos.size:,} blocks negative — vs global block "
             f"ρ = {grho.statistic:+.3f}. The local signal is consistently negative even where "
             "the global correlation looks weak.\n")
lines.append("## 7. Sensitivities\n")
lines.append("| sensitivity | paired Δ (≥18 vs <18) | % neg | VD A | ψ̂ |")
lines.append("|---|---|---|---|---|")
for k, v in sens.items():
    if k.startswith("block_"):
        lines.append(f"| {k.replace('_',' ')} | {v['paired_median_delta']:+.3f} "
                     f"[{v['paired_ci'][0]:+.3f},{v['paired_ci'][1]:+.3f}] | {v['paired_pct_neg']:.1f} | "
                     f"{v['VD_A']} | {v['psi_hat']:.2f} |")
    elif k.startswith("metric_"):
        lines.append(f"| {k.replace('_',' ')} | {v['paired_median_delta']:+.3f} | {v['paired_pct_neg']:.1f} | – | – |")
    elif k == "blacksummer_1920":
        lines.append(f"| Black Summer only (FESM1920) | {v['paired_median_delta']:+.3f} "
                     f"[{v['paired_ci'][0]:+.3f},{v['paired_ci'][1]:+.3f}] | {v['paired_pct_neg']:.1f} | "
                     f"{v['VD_A']} | – |")
lines.append("\nvegForm-stratified paired Δ: `a4_paired_delta_by_vegform_3km.csv`.\n")
lines.append("## 8. Anomaly map\n")
lines.append("`a4_severity_anomaly_3km.tif` + quicklook: within-block demeaned max severity — "
             "red = burnt higher than the local 3-km mean, blue = lower. Overlay geology/soils "
             "to see the mechanism.\n")
lines.append("## Suggested letter framing\n")
if psi_ci[0] <= 18 <= psi_ci[1]:
    _cp_clause = (f"a changepoint search independently places the breakpoint at "
                  f"ψ̂ = {psi_hat:.1f} (95% CI {psi_ci[0]:.1f}–{psi_ci[1]:.1f})")
else:
    _cp_clause = (f"a changepoint search does not isolate a unique breakpoint "
                  f"(ψ̂ = {psi_hat:.1f}, 95% CI {psi_ci[0]:.1f}–{psi_ci[1]:.1f}) — the "
                  f"relationship is graded, and the threshold claim rests on the upper-tail "
                  f"contrasts above rather than a detected step")
lines.append(f"> Reviewers questioned whether ρ ≈ −0.13 supports the claim that high-CHRI "
             f"refugia (CHRI ≥ 18) burn less severely. We agree a global correlation is the "
             f"wrong statistic for a threshold claim: it pools a flat low/mid range with the "
             f"upper tail. Re-analysed at honest block-level sample sizes with threshold-aligned "
             f"statistics, the upper-tail effect is robust: within 3-km blocks (which absorb "
             f"terrain, soil and climate at the local scale), CHRI ≥ 18 pixels burn at lower "
             f"maximum severity than CHRI < 18 pixels in the same block (median Δ = "
             f"{c18.paired_median_delta:+.3f} class units, {c18.paired_pct_negative:.0f}% of blocks "
             f"negative, block-bootstrap CI [{c18.paired_delta_ci_lo:+.3f}, "
             f"{c18.paired_delta_ci_hi:+.3f}]); the dose–response is monotonic across bins 2–20; "
             f"{_cp_clause}; and the odds of a Med-High+ maximum "
             f"severity are {abs(1-or4)*100:.0f}% lower at CHRI ≥ 18 (OR {or4:.2f}, "
             f"cluster-robust CI {or4_ci[0]:.2f}–{or4_ci[1]:.2f}). The effect holds across block "
             f"sizes (1–5 km), severity metrics (max / mean-given-burnt / last), the Black Summer "
             f"season alone, and vegetation-form strata.\n")
_p3 = pair_df[(pair_df.scheme == "3-bin") & (pair_df.compared_with == "2-11")].iloc[0]
_c3f = cat_df[cat_df.scheme == "3-bin"].set_index("category")
lines.append("> Categorical framing (simple presentation): binning CHRI into categories "
             "(2–11 / 12–17 / 18–20) and comparing mean FESM severity gives "
             f"{_c3f.loc['2-11','mean_sev']:.2f} → {_c3f.loc['12-17','mean_sev']:.2f} → "
             f"{_c3f.loc['18-20','mean_sev']:.2f} class units. The 18–20 category burns "
             "lower than every other category both across blocks (Kruskal–Wallis p = "
             f"{fmt_p(cat_kw['3-bin']['p'])}) and within the same blocks (vs 2–11: paired "
             f"Δ = {_p3.paired_median_delta:+.3f}, {_p3.paired_pct_negative:.0f}% of blocks "
             "negative).\n")
lines.append("## Caveats\n")
lines.append("1. Severity is FESM max-class across 7 seasons (the paper's metric); Black-Summer-"
             "only sensitivity provided.\n")
lines.append("2. Block-clustered designs control place at ≥3-km scale; finer-scale terrain "
             "heterogeneity within blocks remains (semivariogram range justifies 3 km as the "
             "independence scale, A3).\n")
lines.append("3. Effect sizes are modest in class units (Δ ≈ −0.13 of a 2–5 scale) — the claim "
             "is a consistent reduction, not a dramatic one; present it as such.\n")
lines.append("4. Observational: CHRI is temperature/moisture-based; part of the severity "
             "reduction is fuel moisture mediated — that is the proposed mechanism, not a "
             "confounder to remove.\n")
open(f"{OUT}/A4_threshold_confirmation_summary.md", "w").write("\n".join(lines))
log(f"DONE. Outputs in {OUT}")