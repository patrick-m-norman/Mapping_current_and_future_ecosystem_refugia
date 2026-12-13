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
# 3. PART 1 — DOSE-RESPONSE (block-level)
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

