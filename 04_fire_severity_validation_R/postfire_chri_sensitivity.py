#!/usr/bin/env python3
# =============================================================================
# Post-fire CHRI rebuild (2021-2025) as a map-shift sensitivity test.
#
# Rebuilds CHRI = NDMIdec + RevThermaldec using ONLY the 2021-2025 post-fire
# LST_NoEm and NDMI layers, holding the published per-PCT decile recipe exactly
# constant (347 PCTs; zonal quantiles -> findInterval; thermal reversed so
# cool=high; CHRI range 2-20), then compares it with the published CHRI.
#
# Steps: warp inputs to the 30 m EPSG:28356 grid; clip to vegetation
# (PCTID>1, keep A>0); per-PCT deciles; reverse thermal; sum; compare.
#
# Inputs:  afterBlackSummer LST_NoEm + NDMI layers, PCTID_30m.tif,
#          TempMoist_combined.tif (published CHRI)
# Outputs: ./outputs/ (tif, csv, png, json, md)
# =============================================================================
import os, sys, time, json
import numpy as np
import pandas as pd
from osgeo import gdal
gdal.UseExceptions()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

BASE = "/media/patrick/Patricks_HD/Northern_rivers_NESP/Spatial_data/Remotely_sensed_datasets/Refugia_analysis"
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

LST_SRC  = f"{BASE}/after_review_analyses/afterBlackSummer/LST/Mean_Yearly_95th_Percentile_LST_NoEm_Masked.tif"
NDMI_SRC = f"{BASE}/after_review_analyses/afterBlackSummer/NDMI/NorthernRivers_NDMI_Allocated_Radiation.tif"
PCTID_P  = f"{BASE}/NDMI_2000_2025_dataset/PCTID_30m.tif"
VEGFORM  = f"{BASE}/NDMI_2000_2025_dataset/vegForm_30m.tif"
CHRI_PUB = f"{BASE}/Final_decile_layers/TempMoist_combined.tif"

# target grid extent (minX,minY,maxX,maxY), matching the PCTID/CHRI grid
TE = (369771.2904960999730974, 6630562.1517419600859284,
      562311.2904960999730974, 6885322.1517419600859284)
NBINS = 10
HA_PER_PX = 30.0 * 30.0 / 1e4   # 0.09 ha

# -----------------------------------------------------------------------------
def warp(src, dst):
    log(f"warp {os.path.basename(src)} -> EPSG:28356/30m ...")
    gdal.Warp(dst, src, format="GTiff", dstSRS="EPSG:28356",
              outputBounds=TE, xRes=30, yRes=30,
              outputType=gdal.GDT_Float32, resampleAlg=gdal.GRA_Average,
              creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
              warpOptions=["NUM_THREADS=ALL_CPUS"])
    ds = gdal.Open(dst); b = ds.GetRasterBand(1)
    log(f"  -> {ds.RasterXSize}x{ds.RasterYSize} {gdal.GetDataTypeName(b.DataType)}")
    return dst

def read_arr(p, dt=gdal.GDT_Float32):
    ds = gdal.Open(p)
    return ds.GetRasterBand(1).ReadAsArray(buf_type=dt)

def clip_veg(arr, pctid):
    """published gdal_calc rule: (A*(B>1)) * where((A*(B>1))<=0, nan, 1)
       == keep A where PCTID>1 and A>0, else nan."""
    prod = np.where(pctid > 1, arr, np.float32(0.0))
    return np.where(prod > 0, prod, np.float32(np.nan)).astype(np.float32)

def per_pct_deciles(arr, pctid):
    """per-PCT deciles 1..10 (terra zonal-quantile + findInterval(all.inside=TRUE)).
    nan where the pixel is not valid vegetation / not finite."""
    H, W = arr.shape
    af = arr.ravel()                 # float32 view
    pf = pctid.ravel()
    vidx = np.flatnonzero(np.isfinite(af) & (pf > 1))
    out = np.full(af.size, np.nan, dtype=np.float32)
    if vidx.size == 0:
        return out.reshape(H, W)
    pv = pf[vidx].astype(np.int32)
    av = af[vidx]
    order = np.argsort(pv, kind="stable")
    pv_s, av_s = pv[order], av[order]
    uniq, starts = np.unique(pv_s, return_index=True)
    ends = np.append(starts[1:], pv_s.size)
    for i in range(uniq.size):
        s, e = starts[i], ends[i]
        vals = av_s[s:e].astype(np.float64)
        breaks = np.quantile(vals, np.linspace(0, 1, NBINS + 1))   # ascending
        if not np.all(np.isfinite(breaks)):
            continue
        b = np.clip(np.searchsorted(breaks, vals, side="right"), 1, NBINS)
        out[vidx[order[s:e]]] = b.astype(np.float32)   # map back through vidx!
    return out.reshape(H, W)

def save_tif(path, arr, ref_ds, nodata=np.nan):
    drv = gdal.GetDriverByName("GTiff")
    dst = drv.Create(path, ref_ds.RasterXSize, ref_ds.RasterYSize, 1,
                     gdal.GDT_Float32,
                     options=["COMPRESS=DEFLATE", "TILED=YES"])
    dst.SetGeoTransform(ref_ds.GetGeoTransform())
    dst.SetProjection(ref_ds.GetProjection())
    dst.GetRasterBand(1).WriteArray(arr.astype(np.float32))
    dst.GetRasterBand(1).SetNoDataValue(nodata)
    dst.FlushCache(); dst = None
    return path

# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    ref = gdal.Open(PCTID_P)
    gt, proj = ref.GetGeoTransform(), ref.GetProjection()
    log(f"reference grid: {ref.RasterXSize}x{ref.RasterYSize} origin=({gt[0]:.4f},{gt[3]:.4f})")

    # 1. warp ---------------------------------------------------------------
    lst_w = warp(LST_SRC,  f"{OUT}/_LST_NoEm_warped.tif")
    ndmi_w = warp(NDMI_SRC, f"{OUT}/_NDMI_warped.tif")

    # alignment check
    for p in (lst_w, ndmi_w):
        d = gdal.Open(p); g = d.GetGeoTransform()
        assert abs(g[0]-gt[0]) < 1.0 and abs(g[3]-gt[3]) < 1.0, f"{p} origin mismatch"
        assert d.RasterXSize == ref.RasterXSize and d.RasterYSize == ref.RasterYSize
    log("alignment OK (warped grids match PCTID/CHRI)")

    # 2. read + clip ---------------------------------------------------------
    pctid = ref.GetRasterBand(1).ReadAsArray()
    lst  = read_arr(lst_w);  ndmi = read_arr(ndmi_w)
    lst_c  = clip_veg(lst, pctid)
    ndmi_c = clip_veg(ndmi, pctid)
    log(f"clipped valid px: LST={int(np.isfinite(lst_c).sum()):,}  NDMI={int(np.isfinite(ndmi_c).sum()):,}")
    log(f"  (NDMI clipped min={np.nanmin(ndmi_c):.3f} — confirms published clip drops dry NDMI)")

    # 3. per-PCT deciles -----------------------------------------------------
    log("per-PCT deciles: NDMI (wet=high) ...")
    ndmi_dec = per_pct_deciles(ndmi_c, pctid)
    log("per-PCT deciles: LST_NoEm (warm=high) ...")
    lst_dec_raw = per_pct_deciles(lst_c, pctid)
    lst_dec_rev = (11.0 - lst_dec_raw).astype(np.float32)     # cool=high
    log(f"  NDMIdec valid={int(np.isfinite(ndmi_dec).sum()):,}  "
        f"RevLSTdec valid={int(np.isfinite(lst_dec_rev).sum()):,}")

    # 4. CHRI ----------------------------------------------------------------
    chri = ndmi_dec + lst_dec_rev
    chri[~(np.isfinite(ndmi_dec) & np.isfinite(lst_dec_rev))] = np.nan
    vch = np.isfinite(chri) & (chri > 0)
    log(f"CHRI_postfire: valid={int(vch.sum()):,}  range=[{np.nanmin(chri):.0f},{np.nanmax(chri):.0f}]  "
        f"mean={np.nanmean(chri):.2f}")
    outside_veg = int((vch & ~(pctid > 1)).sum())
    assert outside_veg == 0, f"CHRI valid outside vegetation: {outside_veg}"
    log(f"sanity: CHRI valid outside vegetation = {outside_veg} (must be 0)")
    save_tif(f"{OUT}/CHRI_postfire_2021_2025.tif", chri, ref)
    save_tif(f"{OUT}/NDMIdec_postfire.tif", ndmi_dec, ref)
    save_tif(f"{OUT}/RevLSTdec_postfire.tif", lst_dec_rev, ref)

    # 5. compare to published CHRI ------------------------------------------
    chri_pub = read_arr(CHRI_PUB).astype(np.float32)   # Byte, 0 = nodata
    vp = np.isfinite(chri_pub) & (chri_pub > 0)
    both = vp & vch
    log(f"valid px: published={int(vp.sum()):,}  postfire={int(vch.sum()):,}  both={int(both.sum()):,}")

    from scipy.stats import pearsonr, spearmanr
    bi = np.flatnonzero(both.ravel())
    rng = np.random.default_rng(42)
    sel = rng.choice(bi.size, min(3_000_000, bi.size), replace=False)
    a = chri_pub.ravel()[bi[sel]]; b = chri.ravel()[bi[sel]]
    pr = pearsonr(a, b); sr = spearmanr(a, b)
    log(f"spatial agreement: Pearson r={pr.statistic:.4f}  Spearman rho={sr.statistic:.4f}")

    # area by threshold
    rows = []
    for thr in (12, 14, 16, 18, 20):
        ap = int((vp & (chri_pub >= thr)).sum()); aq = int((vch & (chri >= thr)).sum())
        rows.append(dict(chri_threshold=thr,
                         published_ha=round(ap*HA_PER_PX, 1), postfire_ha=round(aq*HA_PER_PX, 1),
                         delta_ha=round((aq-ap)*HA_PER_PX, 1),
                         pct_change=round(100*(aq-ap)/max(ap,1), 2)))
    area = pd.DataFrame(rows); area.to_csv(f"{OUT}/chri_area_by_threshold.csv", index=False)
    log("CHRI>=18 (headline refugia) area:")
    log(area.to_string(index=False))

    # CHRI>=18 transition (2x2) on common-valid pixels
    pub_hi = vp & (chri_pub >= 18); post_hi = vch & (chri >= 18)
    trans = {
        "refugia_both":        int((pub_hi & post_hi & both).sum()),
        "refugia_pub_only":    int((pub_hi & ~post_hi & both).sum()),
        "refugia_postfire_only": int((~pub_hi & post_hi & both).sum()),
        "neither":             int((~pub_hi & ~post_hi & both).sum()),
    }
    for k in list(trans): trans[k+"_ha"] = round(trans[k]*HA_PER_PX, 1)
    log(f"CHRI>=18 transition: {trans}")

    # per-PCT mean shift (over common-valid pixels)
    pf = pctid.ravel(); pubf = chri_pub.ravel(); postf = chri.ravel(); bf = both.ravel()
    idx = np.flatnonzero(bf)
    pct_v = pf[idx].astype(np.int64)
    mx = int(pct_v.max()) + 1
    cnt = np.bincount(pct_v, minlength=mx)
    pub_sum = np.bincount(pct_v, weights=pubf[idx], minlength=mx)
    post_sum = np.bincount(pct_v, weights=postf[idx], minlength=mx)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_pub = pub_sum/cnt; m_post = post_sum/cnt
    pctdf = pd.DataFrame(dict(pct=np.arange(mx), n=cnt,
                              pub_mean=np.where(cnt>0, m_pub, np.nan),
                              post_mean=np.where(cnt>0, m_post, np.nan)))
    pctdf = pctdf[pctdf.n > 0].copy()
    pctdf["delta"] = pctdf.post_mean - pctdf.pub_mean
    pctdf = pctdf.sort_values("delta")
    pctdf.to_csv(f"{OUT}/per_pct_chri_shift.csv", index=False)
    log("per-PCT mean CHRI shift — top 5 losers / gainers:")
    log(pctdf.head(5).to_string(index=False))
    log(pctdf.tail(5).to_string(index=False))

    # binned transition matrix (CSV)
    lbl = ["2-9", "10-13", "14-17", "18-20"]
    def binv(x):
        return np.digitize(x, [10, 14, 18])  # 0:<10,1:10-13,2:14-17,3:18-20
    bp = binv(chri_pub[both]); bq = binv(chri[both])
    tm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(tm, (bp, bq), 1)
    tmdf = pd.DataFrame(tm, index=[f"pub_{l}" for l in lbl], columns=[f"post_{l}" for l in lbl])
    tmdf.to_csv(f"{OUT}/chri_transition_matrix.csv")
    log("CHRI class transition matrix (rows=published, cols=postfire):")
    log(tmdf.to_string())

    # difference raster
    diff = np.where(both, chri - chri_pub, np.nan).astype(np.float32)
    save_tif(f"{OUT}/CHRI_diff_postfire_minus_pub.tif", diff, ref)

    # ---- figures -----------------------------------------------------------
    # fig 1: histograms
    fig, ax = plt.subplots(figsize=(7, 4.5))
    hs = 200000
    ax.hist(chri_pub[vp].ravel()[rng.choice(vp.sum(), min(hs, vp.sum()), replace=False)],
            bins=np.arange(1, 22), alpha=0.55, label="published CHRI", color="#2c7fb8", density=True)
    ax.hist(chri[vch].ravel()[rng.choice(vch.sum(), min(hs, vch.sum()), replace=False)],
            bins=np.arange(1, 22), alpha=0.55, label="post-fire CHRI (2021-25)", color="#d95f0e", density=True)
    ax.axvline(18, ls="--", c="k", lw=1); ax.text(18.1, ax.get_ylim()[1]*0.9, "CHRI>=18", fontsize=8)
    ax.set_xlabel("CHRI"); ax.set_ylabel("density"); ax.legend(); ax.set_title("CHRI distribution: published vs post-Black-Summer")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_chri_histograms.png", dpi=150); plt.close(fig)

    # fig 2: difference map (downsampled preview)
    st = 4
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(diff[::st, ::st], cmap="RdBu_r", vmin=-6, vmax=6, origin="upper")
    ax.set_title("CHRI change: post-fire − published  (red = gain, blue = loss)")
    fig.colorbar(im, ax=ax, label="Δ CHRI"); fig.tight_layout()
    fig.savefig(f"{OUT}/fig_chri_difference.png", dpi=140); plt.close(fig)

    # fig 3: CHRI>=18 extent side by side
    fig, axes = plt.subplots(1, 2, figsize=(11, 7))
    pub_mask = np.where(vp & (chri_pub >= 18), 1, np.nan)
    post_mask = np.where(vch & (chri >= 18), 1, np.nan)
    axes[0].imshow(pub_mask[::st, ::st], cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[0].set_title(f"published CHRI>=18\n{int((vp&(chri_pub>=18)).sum())*HA_PER_PX:,.0f} ha")
    axes[1].imshow(post_mask[::st, ::st], cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[1].set_title(f"post-fire CHRI>=18\n{int((vch&(chri>=18)).sum())*HA_PER_PX:,.0f} ha")
    for ax_ in axes: ax_.axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_chri18_extent.png", dpi=140); plt.close(fig)

    # ---- summary json + markdown ------------------------------------------
    summary = dict(
        pearson_r=float(pr.statistic), spearman_rho=float(sr.statistic),
        valid_pub=int(vp.sum()), valid_postfire=int(vch.sum()), valid_both=int(both.sum()),
        area_by_threshold=rows, transition_18=trans,
        n_pct_with_shift=int(pctdf.shape[0]),
        median_pct_delta=float(np.median(pctdf.delta)),
        caveats=["thermal product LST_NoEm — same family as the published BT_NoEmissivity input (pure time-window sensitivity)",
                 "published clip drops negative (dry) NDMI — replicated",
                 "2021-23 fires inside index window — map-shift sensitivity, not independent validation"],
        runtime_s=round(time.time()-t0, 1))
    json.dump(summary, open(f"{OUT}/a1_summary.json", "w"), indent=2)

    md = []
    md.append("# A1 — Post-Black-Summer CHRI rebuild (2021–2025) vs published\n")
    md.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} on mac mini; runtime {summary['runtime_s']} s._\n")
    md.append("## Method\n")
    md.append("Rebuilt CHRI = NDMIdec + RevLSTdec using **only 2021–2025** after-Black-Summer "
              "LST_NoEm + NDMI, following the published per-PCT decile recipe exactly "
              "(347 PCTs; zonal quantiles → findInterval; thermal reversed so cool=high).\n")
    md.append("## Headline comparison\n")
    md.append(f"- Spatial agreement on common-valid pixels (n={summary['valid_both']:,}): "
              f"**Pearson r = {pr.statistic:.3f}**, **Spearman ρ = {sr.statistic:.3f}**.\n")
    md.append(f"- Valid pixels: published {summary['valid_pub']:,}, post-fire {summary['valid_postfire']:,}.\n")
    md.append("### CHRI area by threshold (ha)\n")
    md.append(area.to_markdown(index=False) + "\n")
    md.append(f"- **CHRI≥18 (headline refugia):** published {trans['refugia_pub_only']+trans['refugia_both']:,} px "
              f"({(trans['refugia_pub_only']+trans['refugia_both'])*HA_PER_PX:,.0f} ha) → post-fire "
              f"{trans['refugia_postfire_only']+trans['refugia_both']:,} px "
              f"({(trans['refugia_postfire_only']+trans['refugia_both'])*HA_PER_PX:,.0f} ha).\n")
    md.append(f"  - retained as refugia: {trans['refugia_both']:,} px; lost: {trans['refugia_pub_only']:,} px; "
              f"gained: {trans['refugia_postfire_only']:,} px.\n")
    md.append("### CHRI class transition (rows = published, cols = post-fire)\n")
    md.append(tmdf.to_markdown() + "\n")
    md.append(f"### Per-PCT shift\nMedian per-PCT mean-CHRI change = **{np.median(pctdf.delta):+.3f}** "
              f"across {pctdf.shape[0]} PCTs (see `per_pct_chri_shift.csv`).\n")
    md.append("## Caveats (state in response letter)\n")
    for c in summary["caveats"]:
        md.append(f"- {c}")
    md.append("")
    open(f"{OUT}/A1_postfire_chri_summary.md", "w").write("\n".join(md))
    log(f"DONE in {time.time()-t0:.0f}s. Outputs in {OUT}")

if __name__ == "__main__":
    main()