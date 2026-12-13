#!/usr/bin/env python3
# ============================================================================
# Robust CHRI-fire-severity assessment at block level.
#
# Aggregates CHRI and max fire severity to spatial blocks (primary ~3 km;
# sensitivity 1/2/4/5 km) so the block is the unit of inference, and estimates:
#   - experimental semivariograms of CHRI and max severity (block-size
#     justification);
#   - block-level Spearman correlation;
#   - within-block paired upper-tail contrast (CHRI>=18 vs <18, same block);
#   - two-sample block-level contrasts (bins 18-20 vs 2-6; >=15 vs 2-6);
#   - severity-metric sensitivity (max vs mean-given-burnt vs last).
# Block-bootstrap CIs and Vargha-Delaney A effect sizes; n reported throughout.
#
# Inputs:  Final_decile_layers/TempMoist_combined.tif (CHRI)
#          Final_decile_layers/fire_severity_comparison/warped_fesm_tifs/
# Outputs: ./outputs/ (csv, png, md)
# ============================================================================
import os, sys, time, json
import numpy as np
from osgeo import gdal
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

gdal.UseExceptions()
BASE = ("/media/patrick/Patricks_HD/Northern_rivers_NESP/Spatial_data/"
        "Remotely_sensed_datasets/Refugia_analysis")
CHRI_F   = f"{BASE}/Final_decile_layers/TempMoist_combined.tif"
FESM_DIR = f"{BASE}/Final_decile_layers/fire_severity_comparison/warped_fesm_tifs"
OUT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

FESM_ORDER = ["FESM1617_clipped.tif","FESM1718_clipped.tif","FESM1819_clipped.tif",
              "FESM1920_clipped.tif","FESM2021_clipped.tif","FESM2122_clipped.tif",
              "FESM2223_clipped.tif"]           # chronological (oldest -> newest)
FESM_NODATA = -32768
RNG = np.random.default_rng(20261206)

# block sizes in PIXELS (multiples of 30 m closest to nominal km)
BLOCK_PX = {1:33, 2:67, 3:100, 4:133, 5:167}
PRIMARY_BK = 3

def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ----------------------------------------------------------------------------
# 1. LOAD RASTERS + BUILD PER-PIXEL TABLE
# ----------------------------------------------------------------------------
def read_array(path):
    ds = gdal.Open(path)
    return ds.GetRasterBand(1).ReadAsArray(), ds.RasterXSize, ds.RasterYSize

log("Loading CHRI ...")
chri, W, H = read_array(CHRI_F)
chri = chri.astype(np.int16)
log(f"  CHRI {W}x{H}, range {chri.min()}..{chri.max()}")

log("Loading FESM stack + building per-pixel severity statistics ...")
maxsev = np.zeros((H, W), dtype=np.int16)     # max class across years (0 if never burnt)
has_fesm = np.zeros((H, W), dtype=bool)       # pixel has >=1 valid FESM year
sum_burnt = np.zeros((H, W), dtype=np.float32)# sum of class over burnt years
n_burnt   = np.zeros((H, W), dtype=np.int8)   # count of burnt years (class>=2)
lastsev   = np.full((H, W), -1, dtype=np.int16)  # class in most recent burnt year

for fi, fn in enumerate(FESM_ORDER):
    arr, w, h = read_array(os.path.join(FESM_DIR, fn))
    assert (w, h) == (W, H), f"{fn} grid mismatch"
    valid = arr != FESM_NODATA
    has_fesm |= valid
    a = np.where(valid, arr, 0).astype(np.int16)
    burnt = a >= 2
    # running max (only over valid years)
    maxsev = np.where(valid, np.maximum(maxsev, a), maxsev)
    # mean-given-burnt accumulators
    sum_burnt += np.where(burnt, a, 0).astype(np.float32)
    n_burnt   += burnt.astype(np.int8)
    # last (most recent) burnt year wins -> overwrite as we move forward in time
    lastsev = np.where(burnt, a, lastsev)
    del arr, valid, a, burnt
    log(f"  {fn}: cumulative burnt px = {int((n_burnt>0).sum()):,}")

means_ev = np.where(n_burnt > 0, sum_burnt / np.maximum(n_burnt, 1), np.nan).astype(np.float32)
burnt_px = (n_burnt > 0) & has_fesm
chri_valid = (chri >= 2) & (chri <= 20)
analysis_valid = chri_valid & has_fesm     # CHRI valid AND >=1 FESM year

log(f"  CHRI-valid px            : {int(chri_valid.sum()):,}")
log(f"  FESM-valid px            : {int(has_fesm.sum()):,}")
log(f"  analysis-valid (both)    : {int(analysis_valid.sum()):,}")
log(f"  burnt (maxsev>=2) within : {int((analysis_valid & burnt_px).sum()):,}")

# pixel coordinate grids (for semivariogram + blocks)
yy, xx = np.indices((H, W))
# ground coords via geotransform of CHRI
ds = gdal.Open(CHRI_F); gt = ds.GetGeoTransform()
x0, y0 = gt[0], gt[3]
gx = x0 + (xx + 0.5) * gt[1]
gy = y0 + (yy + 0.5) * gt[2]   # gt[2] negative
del xx, yy

# ----------------------------------------------------------------------------
# 2. EXPERIMENTAL SEMIVARIOGRAM  (CHRI + max-severity)
# ----------------------------------------------------------------------------
def semivariogram_windows(z2d, valid2d, max_lag=12000.0, bin_w=150.0,
                          win=500, step=5, n_win=3, pix=30.0):
    """Windowed dense-lattice experimental semivariogram.

    Takes n_win x n_win contiguous windows spread across the raster and
    subsamples a lattice every `step` px inside each, so nearest pairs are only
    `step*pix` m apart. Pairwise semivariances are pooled by lag bin across
    windows; the diagonal (self-pair, lag 0) is excluded.
    """
    H, W = z2d.shape
    nb = int(max_lag / bin_w)
    sum_g = np.zeros(nb); cnt_g = np.zeros(nb)
    xs = np.linspace(0, W - win, n_win).astype(int)
    ys = np.linspace(0, H - win, n_win).astype(int)
    npts = 0
    for y0 in ys:
        for x0 in xs:
            m = valid2d[y0:y0+win, x0:x0+win]
            if m.sum() < 50:
                continue
            gy_, gx_ = np.mgrid[0:win:step, 0:win:step]
            sel = m[gy_, gx_]
            px = ((x0 + gx_[sel]) * pix).astype(np.float64)
            py = ((y0 + gy_[sel]) * pix).astype(np.float64)
            pz = z2d[y0:y0+win, x0:x0+win][gy_[sel], gx_[sel]].astype(np.float64)
            mm = px.size; npts += mm
            CH = 512
            for i in range(0, mm, CH):
                dx = px[i:i+CH, None] - px[None, :]
                dy = py[i:i+CH, None] - py[None, :]
                d = np.sqrt(dx*dx + dy*dy)
                dz = pz[i:i+CH, None] - pz[None, :]
                g2 = 0.5 * dz * dz
                b = (d / bin_w).astype(int)
                ok = (b > 0) & (b < nb)
                np.add.at(sum_g, b[ok], g2[ok])
                np.add.at(cnt_g, b[ok], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = np.where(cnt_g > 0, sum_g / cnt_g, np.nan)
    lagc = (np.arange(nb) + 0.5) * bin_w
    return lagc, gamma, cnt_g, npts

log("Semivariogram of CHRI (windowed dense lattice) ...")
lagc_c, gam_c, cnt_c, npts_c = semivariogram_windows(
    chri.astype(np.float64), (chri >= 2) & (chri <= 20))
log(f"  CHRI: {npts_c:,} lattice points across 3x3 windows")
log("Semivariogram of max-severity (burnt px) ...")
lagc_s, gam_s, cnt_s, npts_s = semivariogram_windows(
    maxsev.astype(np.float64), analysis_valid & burnt_px)
log(f"  sev : {npts_s:,} lattice points")

def semi_range(lagc, gamma, cnt, frac=0.95, min_count=200):
    """First lag whose gamma reaches `frac` of the plateau (median of the last 5
    populated bins); bins with < min_count pairs are ignored."""
    populated = (~np.isnan(gamma)) & (cnt >= min_count)
    plate = np.nanmedian(gamma[populated][-5:])
    thr = frac * plate
    above = np.where(populated & (gamma >= thr))[0]
    return (lagc[above[0]] if above.size else np.nan), plate

rng_c90, plate_c = semi_range(lagc_c, gam_c, cnt_c, 0.90)
rng_c95, _       = semi_range(lagc_c, gam_c, cnt_c, 0.95)
rng_s90, plate_s = semi_range(lagc_s, gam_s, cnt_s, 0.90)
rng_s95, _       = semi_range(lagc_s, gam_s, cnt_s, 0.95)
rng_c, rng_s = rng_c95, rng_s95   # recommended block size ~ 95% range
log(f"  CHRI semivariogram: sill~{plate_c:.2f}, range90~{rng_c90:.0f} m, range95~{rng_c95:.0f} m")
log(f"  sev  semivariogram: sill~{plate_s:.2f}, range90~{rng_s90:.0f} m, range95~{rng_s95:.0f} m")

# direct adjacent-pixel (lag-1, 30 m) autocorrelation check
def lag1_corr(a, mask):
    mh = mask[:, :-1] & mask[:, 1:];  rh = np.corrcoef(a[:, :-1][mh], a[:, 1:][mh])[0, 1]
    mv = mask[:-1, :] & mask[1:, :];  rv = np.corrcoef(a[:-1, :][mv], a[1:, :][mv])[0, 1]
    return float((rh + rv) / 2)
r_chri_lag1 = lag1_corr(chri.astype(np.float64), (chri >= 2) & (chri <= 20))
r_sev_lag1  = lag1_corr(maxsev.astype(np.float64), analysis_valid & burnt_px)
log(f"  lag-1 (30 m) corr: CHRI r={r_chri_lag1:.3f}, max-severity r={r_sev_lag1:.3f}")

fig, ax = plt.subplots(figsize=(8,5))
ax.plot(lagc_c/1000, gam_c, "o-", color="#2C7BB6", label="CHRI", ms=4)
ax.plot(lagc_s/1000, gam_s, "s-", color="#B2182B", label="max-severity (burnt)", ms=4)
ax.axhline(plate_c, ls="--", c="#2C7BB6", lw=0.8, alpha=0.6)
ax.axhline(plate_s, ls="--", c="#B2182B", lw=0.8, alpha=0.6)
if not np.isnan(rng_c): ax.axvline(rng_c/1000, ls=":", c="#2C7BB6", alpha=0.7)
if not np.isnan(rng_s): ax.axvline(rng_s/1000, ls=":", c="#B2182B", alpha=0.7)
ax.set_xlabel("Lag distance (km)"); ax.set_ylabel("Semivariance γ(h)")
ax.set_title("Experimental semivariograms — CHRI and max fire severity")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/semivariograms.png", dpi=200); plt.close(fig)
pd.DataFrame({"lag_m":lagc_c,"gamma_chri":gam_c,"count_chri":cnt_c,
              "gamma_sev":gam_s,"count_sev":cnt_s}).to_csv(
    f"{OUT}/semivariogram.csv", index=False)
json.dump({"chri_range90_m":float(rng_c90),"chri_range95_m":float(rng_c95),
           "sev_range90_m":float(rng_s90),"sev_range95_m":float(rng_s95),
           "chri_sill":float(plate_c),"sev_sill":float(plate_s),
           "chri_lag1_corr":r_chri_lag1,"sev_lag1_corr":r_sev_lag1,
           "chri_n_points":int(npts_c),"sev_n_points":int(npts_s),
           "method":"windowed dense lattice (3x3 contiguous 15km windows, 150m lattice)"},
          open(f"{OUT}/semivariogram_summary.json","w"), indent=2)

# ----------------------------------------------------------------------------
# 3. BLOCK AGGREGATION  (per block size)
# ----------------------------------------------------------------------------
def block_aggregate(bs_px):
    nrb = int(np.ceil(H / bs_px)); ncb = int(np.ceil(W / bs_px))
    bid = (yy_b := (np.arange(H)[:,None] // bs_px)) * ncb + (np.arange(W)[None,:] // bs_px)
    nblk = nrb * ncb
    av = analysis_valid.ravel(); bp = (analysis_valid & burnt_px).ravel()
    b_id = bid.ravel()
    ch = chri.ravel().astype(np.float64)
    ms = maxsev.ravel().astype(np.float64)

    n_valid  = np.bincount(b_id[av], minlength=nblk)
    n_burnt  = np.bincount(b_id[bp], minlength=nblk)
    sum_ch   = np.bincount(b_id[av], weights=ch[av], minlength=nblk)
    sum_ms   = np.bincount(b_id[bp], weights=ms[bp], minlength=nblk)
    n_ge18   = np.bincount(b_id[av & (chri.ravel()>=18)], minlength=nblk)
    n_ge15   = np.bincount(b_id[av & (chri.ravel()>=15)], minlength=nblk)
    n_sevhi  = np.bincount(b_id[bp & (maxsev.ravel()>=4)], minlength=nblk)

    with np.errstate(invalid="ignore", divide="ignore"):
        chri_mean = np.where(n_valid>0, sum_ch/n_valid, np.nan)
        sev_mean  = np.where(n_burnt>0, sum_ms/n_burnt, np.nan)
        frac18    = np.where(n_valid>0, n_ge18/n_valid, np.nan)
        frac15    = np.where(n_valid>0, n_ge15/n_valid, np.nan)
        frac_sevhi= np.where(n_burnt>0, n_sevhi/n_burnt, np.nan)

    blk = pd.DataFrame({"block_id":np.arange(nblk),"n_valid":n_valid,"n_burnt":n_burnt,
                        "chri_mean":chri_mean,"sev_mean_max":sev_mean,
                        "frac_chri_ge18":frac18,"frac_chri_ge15":frac15,
                        "frac_sev_ge4":frac_sevhi})

    # block x bin observations (mean max-sev of burnt px per CHRI bin per block)
    key_v = b_id[av]*21 + chri.ravel()[av].astype(int)
    key_b = b_id[bp]*21 + chri.ravel()[bp].astype(int)
    n_pix_bin  = np.bincount(key_v, minlength=nblk*21)
    n_burn_bin = np.bincount(key_b, minlength=nblk*21)
    sum_ms_bin = np.bincount(key_b, weights=ms[bp], minlength=nblk*21)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_bin = np.where(n_burn_bin>0, sum_ms_bin/n_burn_bin, np.nan)
    bb, bi = np.divmod(np.arange(nblk*21), 21)
    obs = pd.DataFrame({"block_id":bb,"bin":bi,"n_pix":n_pix_bin,"n_burnt":n_burn_bin,
                        "mean_sev":mean_bin})
    return blk, obs, nblk

# ----------------------------------------------------------------------------
# 4. STATISTICS
# ----------------------------------------------------------------------------
def boot_ci(stat_fn, groups, n_rep=2000):
    """block bootstrap: groups = list of arrays to resample together (by block)."""
    n = len(groups[0])
    out = np.empty(n_rep)
    for r in range(n_rep):
        idx = RNG.integers(0, n, n)
        out[r] = stat_fn(*[g[idx] for g in groups])
    return out

def vargha_delaney_A(low, high):
    """A = P(high < low) + 0.5 P(equal): prob a random LOW-block value exceeds a
    random HIGH-block value. A>0.5 => high-CHRI blocks have LOWER severity."""
    u = stats.mannwhitneyu(low, high, alternative="two-sided").statistic
    # mannwhitneyu U is for low vs high; A = U/(n1*n2) gives P(low>high)+0.5P(=)
    return u / (low.size * high.size)

results = {}
for bk in sorted(BLOCK_PX):
    bs = BLOCK_PX[bk]
    log(f"=== Block size ~{bk} km ({bs}px = {bs*30} m) ===")
    blk, obs, nblk = block_aggregate(bs)
    blk.to_csv(f"{OUT}/blocks_{bk}km.csv", index=False)
    obs.to_csv(f"{OUT}/blockbin_{bk}km.csv", index=False)

    res = {"block_km":bk,"block_px":bs,"block_m":bs*30,"n_blocks_total":nblk}

    # --- (0) block-level Spearman -------------------------------------------
    use = blk[(blk.n_burnt>=30) & (blk.n_valid>=100) & blk.sev_mean_max.notna()].reset_index(drop=True)
    rho = stats.spearmanr(use.chri_mean, use.sev_mean_max)
    res["spearman_n_blocks"]=int(len(use))
    res["spearman_rho"]=float(rho.statistic)
    res["spearman_p"]=float(rho.pvalue)
    # block bootstrap CI for rho
    cm, sm = use.chri_mean.values, use.sev_mean_max.values
    boots = np.empty(2000)
    for r in range(2000):
        i = RNG.integers(0, len(cm), len(cm))
        boots[r] = stats.spearmanr(cm[i], sm[i]).statistic
    res["spearman_ci95"]=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))]

    # --- (1) within-block paired upper-tail contrast (CHRI>=18 vs <18) ------
    av = analysis_valid.ravel(); bp = (analysis_valid & burnt_px).ravel()
    bid = ((np.arange(H)[:,None]//bs)*int(np.ceil(W/bs)) + (np.arange(W)[None,:]//bs)).ravel()
    ch = chri.ravel(); ms = maxsev.ravel().astype(np.float64)
    g_hi = av & bp & (ch>=18); g_lo = av & bp & (ch<18)
    nblk_i = int(np.ceil(H/bs))*int(np.ceil(W/bs))
    n_hi = np.bincount(bid[g_hi], minlength=nblk_i)
    s_hi = np.bincount(bid[g_hi], weights=ms[g_hi], minlength=nblk_i)
    n_lo = np.bincount(bid[g_lo], minlength=nblk_i)
    s_lo = np.bincount(bid[g_lo], weights=ms[g_lo], minlength=nblk_i)
    ok = (n_hi>=5) & (n_lo>=5)
    delta = np.where(ok, s_hi/np.maximum(n_hi,1) - s_lo/np.maximum(n_lo,1), np.nan)
    d = delta[ok]
    res["paired_n_blocks"]=int(ok.sum())
    res["paired_median_delta"]=float(np.median(d)) if d.size else np.nan
    res["paired_frac_negative"]=float((d<0).mean()) if d.size else np.nan
    if d.size:
        w = stats.wilcoxon(d)
        res["paired_wilcoxon_p"]=float(w.pvalue)
        bs_d = np.empty(2000)
        for r in range(2000):
            i = RNG.integers(0, d.size, d.size); bs_d[r]=np.median(d[i])
        res["paired_delta_ci95"]=[float(np.percentile(bs_d,2.5)),float(np.percentile(bs_d,97.5))]
    # histogram of delta
    if d.size:
        fig,ax=plt.subplots(figsize=(8,5))
        ax.hist(d,bins=40,color="#B2182B",alpha=0.7)
        ax.axvline(np.median(d),c="k",ls="--",lw=2,label=f"median Δ={np.median(d):.3f}")
        ax.axvline(0,c="grey",lw=1)
        ax.set_xlabel("Δ mean max-severity (CHRI≥18 − CHRI<18) within block")
        ax.set_ylabel("N blocks"); ax.set_title(f"Within-block upper-tail contrast (~{bk} km blocks, n={ok.sum()})")
        ax.legend(); fig.tight_layout()
        fig.savefig(f"{OUT}/paired_delta_{bk}km.png",dpi=200); plt.close(fig)

    # --- (2) two-sample block-level contrasts from block x bin obs ----------
    # observation-level: each row = (block, CHRI bin, mean sev of burnt px)
    o = obs[(obs.n_burnt>=5) & (obs.n_pix>=20) & obs.mean_sev.notna()].copy()
    res["obs_n_blockbin"]=int(len(o))
    def two_sample(o, hi_bins, lo_bins, tag):
        hi = o[o.bin.isin(hi_bins)]
        lo = o[o.bin.isin(lo_bins)]
        if len(hi)<10 or len(lo)<10:
            res[f"{tag}_n"]=[int(len(hi)),int(len(lo))]; return
        A = vargha_delaney_A(lo.mean_sev.values, hi.mean_sev.values)
        med_diff = np.median(hi.mean_sev.values) - np.median(lo.mean_sev.values)
        res[f"{tag}_n_blocks"]=[int(hi.block_id.nunique()),int(lo.block_id.nunique())]
        res[f"{tag}_median_hi"]=float(np.median(hi.mean_sev.values))
        res[f"{tag}_median_lo"]=float(np.median(lo.mean_sev.values))
        res[f"{tag}_median_diff"]=float(med_diff)
        res[f"{tag}_VD_A"]=float(A)
        # --- block bootstrap, vectorised via multiplicity replication -------
        # each observation belongs to a block; resampling blocks => replicate an
        # observation's value by how many times its block was drawn.
        ranks, obs_rank = np.unique(o.block_id.values, return_inverse=True)
        nb_r = len(ranks)
        mv = o.mean_sev.values; bnv = o.bin.values
        hi_m = np.isin(bnv, hi_bins); lo_m = np.isin(bnv, lo_bins)
        hi_r = obs_rank[hi_m]; lo_r = obs_rank[lo_m]
        hi_v = mv[hi_m];       lo_v = mv[lo_m]
        n_rep = 1000
        md = np.empty(n_rep); vA = np.empty(n_rep)
        for r in range(n_rep):
            sel = RNG.integers(0, nb_r, nb_r)
            mult = np.bincount(sel, minlength=nb_r)
            H_ = np.repeat(hi_v, mult[hi_r])
            L_ = np.repeat(lo_v, mult[lo_r])
            md[r] = np.median(H_) - np.median(L_)
            try: vA[r] = vargha_delaney_A(L_, H_)
            except Exception: vA[r] = np.nan
        res[f"{tag}_median_diff_ci95"]=[float(np.nanpercentile(md,2.5)),float(np.nanpercentile(md,97.5))]
        res[f"{tag}_VD_A_ci95"]=[float(np.nanpercentile(vA,2.5)),float(np.nanpercentile(vA,97.5))]
        # density figure
        fig,ax=plt.subplots(figsize=(8,5))
        ax.hist(lo.mean_sev.values,bins=20,alpha=0.55,density=True,color="#2C7BB6",label=f"LOW bins {lo_bins} (n={len(lo)})")
        ax.hist(hi.mean_sev.values,bins=20,alpha=0.55,density=True,color="#B2182B",label=f"HIGH bins {hi_bins} (n={len(hi)})")
        ax.set_xlabel("Block-level mean max-severity (burnt px)")
        ax.set_ylabel("Density"); ax.set_title(f"{tag}: VD A={A:.3f}, median diff={med_diff:.3f} (~{bk} km)")
        ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/twosample_{tag}_{bk}km.png",dpi=200); plt.close(fig)

    two_sample(o, list(range(18,21)), list(range(2,7)), "ge18_vs_2to6")
    two_sample(o, list(range(15,21)), list(range(2,7)), "ge15_vs_2to6")

    # --- (3) descriptive per-bin table (block-level) ------------------------
    g = o.groupby("bin")["mean_sev"]
    binsum = pd.DataFrame({
        "bin": g.size().index,
        "n_blockbin_obs": g.size().values,
        "n_blocks": o.groupby("bin")["block_id"].nunique().values,
        "total_n_pix": o.groupby("bin")["n_pix"].sum().values,
        "total_n_burnt": o.groupby("bin")["n_burnt"].sum().values,
        "median_block_mean_sev": g.median().values,
        "q25": g.quantile(0.25).values,
        "q75": g.quantile(0.75).values,
    })
    binsum.to_csv(f"{OUT}/bin_summary_{bk}km.csv", index=False)

    results[bk]=res
    log(f"  blocks with data: {nblk}; paired n={res.get('paired_n_blocks')}; "
        f"spearman rho={res['spearman_rho']:.3f} (n={res['spearman_n_blocks']})")

# ----------------------------------------------------------------------------
# 5. SEVERITY-METRIC SENSITIVITY (mean-given-burnt, last) at primary block size
# ----------------------------------------------------------------------------
log("Severity-metric sensitivity at primary block size ...")
bk = PRIMARY_BK; bs = BLOCK_PX[bk]
nrb=int(np.ceil(H/bs)); ncb=int(np.ceil(W/bs)); nblk=nrb*ncb
bid=((np.arange(H)[:,None]//bs)*ncb+(np.arange(W)[None,:]//bs)).ravel()
av=analysis_valid.ravel(); bp=(analysis_valid&burnt_px).ravel()
sens={}
for metric_name, metric_arr in [("mean_sev",means_ev),("last_sev",lastsev.astype(np.float64))]:
    mv=metric_arr.ravel()
    use_mask = av & bp & np.isfinite(mv) & (mv>=2)
    n_b=np.bincount(bid[use_mask],minlength=nblk)
    s_b=np.bincount(bid[use_mask],weights=mv[use_mask],minlength=nblk)
    with np.errstate(invalid="ignore",divide="ignore"):
        sev_m=np.where(n_b>0,s_b/n_b,np.nan)
    bdf=pd.DataFrame({"block_id":np.arange(nblk),"sev":sev_m,"n_burnt":n_b})
    use=bdf[(bdf.n_burnt>=30)&bdf.sev.notna()].reset_index(drop=True)
    cm=pd.read_csv(f"{OUT}/blocks_{bk}km.csv")
    j=cm.loc[use.block_id.values,["chri_mean"]].reset_index(drop=True)
    rho=stats.spearmanr(j.chri_mean.values,use.sev.values)
    # paired upper-tail with this metric
    g_hi=use_mask&(chri.ravel()>=18); g_lo=use_mask&(chri.ravel()<18)
    n_hi=np.bincount(bid[g_hi],minlength=nblk); s_hi=np.bincount(bid[g_hi],weights=mv[g_hi],minlength=nblk)
    n_lo=np.bincount(bid[g_lo],minlength=nblk); s_lo=np.bincount(bid[g_lo],weights=mv[g_lo],minlength=nblk)
    ok=(n_hi>=5)&(n_lo>=5); delta=np.where(ok,s_hi/np.maximum(n_hi,1)-s_lo/np.maximum(n_lo,1),np.nan)[ok]
    sens[metric_name]={"spearman_rho":float(rho.statistic),"spearman_n":int(len(use)),
                       "paired_n":int(ok.sum()),"paired_median_delta":float(np.median(delta)) if delta.size else np.nan,
                       "paired_frac_neg":float((delta<0).mean()) if delta.size else np.nan}
    log(f"  {metric_name}: spearman rho={rho.statistic:.3f}, paired median Δ={np.median(delta):.3f}" if delta.size else f"  {metric_name}: no paired data")
json.dump(sens,open(f"{OUT}/severity_metric_sensitivity.json","w"),indent=2)

# ----------------------------------------------------------------------------
# 6. SUMMARY + MARKDOWN
# ----------------------------------------------------------------------------
summary=pd.DataFrame(results).T
summary.to_csv(f"{OUT}/a3_stats_summary.csv")
log("Writing markdown summary ...")
lines=["# A3 — Robust CHRI–Fire-Severity Assessment (H4/H5)\n"]
lines.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} on mac mini._\n")
lines.append("## Semivariogram (block-size justification)\n")
lines.append("_Method: windowed dense-lattice sampling (3×3 contiguous 15 km windows, 150 m lattice). "
             "Scattered whole-raster sampling cannot resolve short lags and artefactually flattens the curve._\n")
lines.append(f"- CHRI: sill {plate_c:.2f}, range(90%) **{rng_c90:.0f} m**, range(95%) **{rng_c95:.0f} m**; lag-1 (30 m) corr r = {r_chri_lag1:.3f}")
lines.append(f"- max-severity: sill {plate_s:.2f}, range(90%) **{rng_s90:.0f} m**, range(95%) **{rng_s95:.0f} m**; lag-1 (30 m) corr r = {r_sev_lag1:.3f}")
lines.append(f"- Both variables are strongly spatially structured at 30 m, so pixel-level tests pseudoreplicate; "
             f"blocks ≥ the semivariogram range are treated as ~independent.\n")
lines.append(f"- Primary block size: **~{PRIMARY_BK} km** ({BLOCK_PX[PRIMARY_BK]*30} m); sensitivity 1/2/4/5 km.\n")
lines.append("## Headline: within-block upper-tail contrast (CHRI≥18 vs <18, same block)\n")
lines.append("| block | n blocks | median Δ (≥18 − <18) | 95% CI | % blocks Δ<0 | Wilcoxon p |")
lines.append("|---|---|---|---|---|---|")
for bk in sorted(results):
    r=results[bk]
    ci=r.get("paired_delta_ci95",[np.nan,np.nan])
    lines.append(f"| ~{bk} km | {r.get('paired_n_blocks')} | {r.get('paired_median_delta',np.nan):.3f} | "
                 f"[{ci[0]:.3f}, {ci[1]:.3f}] | {100*r.get('paired_frac_negative',np.nan):.1f}% | {r.get('paired_wilcoxon_p',np.nan):.2e} |")
lines.append("\nΔ<0 ⇒ CHRI≥18 pixels burned at LOWER severity than <18 pixels in the same block.\n")
lines.append("## Block-level Spearman (CHRI mean vs max-severity mean)\n")
lines.append("| block | n blocks | ρ | 95% CI | p |")
lines.append("|---|---|---|---|---|")
for bk in sorted(results):
    r=results[bk]; ci=r["spearman_ci95"]
    lines.append(f"| ~{bk} km | {r['spearman_n_blocks']} | {r['spearman_rho']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {r['spearman_p']:.2e} |")
lines.append("\n## Two-sample block-level contrasts (block×bin mean-severity)\n")
lines.append("| block | contrast | n blocks (hi/lo) | median hi | median lo | median diff | 95% CI | VD A | A 95% CI |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for bk in sorted(results):
    r=results[bk]
    for tag in ["ge18_vs_2to6","ge15_vs_2to6"]:
        if f"{tag}_VD_A" in r:
            n=r[f"{tag}_n_blocks"]; ci=r[f"{tag}_median_diff_ci95"]; aci=r[f"{tag}_VD_A_ci95"]
            lines.append(f"| ~{bk} km | {tag} | {n[0]}/{n[1]} | {r[f'{tag}_median_hi']:.3f} | {r[f'{tag}_median_lo']:.3f} | "
                         f"{r[f'{tag}_median_diff']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {r[f'{tag}_VD_A']:.3f} | [{aci[0]:.3f}, {aci[1]:.3f}] |")
lines.append("\nVD A > 0.5 ⇒ high-CHRI blocks tend to have LOWER severity (supports the refugia claim).\n")
lines.append("## Severity-metric sensitivity (primary block size)\n")
lines.append("| metric | Spearman ρ (n) | paired n | paired median Δ | % Δ<0 |")
lines.append("|---|---|---|---|---|")
lines.append(f"| max (paper) | {results[PRIMARY_BK]['spearman_rho']:.3f} ({results[PRIMARY_BK]['spearman_n_blocks']}) | "
             f"{results[PRIMARY_BK]['paired_n_blocks']} | {results[PRIMARY_BK]['paired_median_delta']:.3f} | {100*results[PRIMARY_BK]['paired_frac_negative']:.1f}% |")
for m,s in sens.items():
    lines.append(f"| {m} | {s['spearman_rho']:.3f} ({s['spearman_n']}) | {s['paired_n']} | {s['paired_median_delta']:.3f} | {100*s['paired_frac_neg']:.1f}% |")
lines.append("\n## Sample sizes (honest n)\n")
lines.append(f"- Analysis-valid pixels (CHRI 2–20 & ≥1 FESM year): **{int(analysis_valid.sum()):,}**")
lines.append(f"- Burnt pixels within those: **{int((analysis_valid&burnt_px).sum()):,}**")
lines.append(f"- Blocks (~{PRIMARY_BK} km) with ≥30 burnt px: **{results[PRIMARY_BK]['spearman_n_blocks']:,}**")
lines.append(f"- Block×bin observations (≥5 burnt px): **{results[PRIMARY_BK]['obs_n_blockbin']:,}**")
open(f"{OUT}/A3_severity_robustness_summary.md","w").write("\n".join(lines))
log("DONE. Outputs in "+OUT)