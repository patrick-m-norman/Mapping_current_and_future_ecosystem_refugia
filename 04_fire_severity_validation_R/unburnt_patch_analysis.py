#!/usr/bin/env python3
# =============================================================================
# CHRI of unburnt patches inside the 2019-20 fire perimeters (roads excluded).
#
# Delineates the unburnt patches that lie INSIDE the 2019-20 fire perimeter,
# using the paper's own unburnt mapping (Uburnt_analysis_layer_cleaned.shp,
# Mackey et al. 2021 method; not FESM), splits them by size, drops road/track
# artefacts, and reports the published CHRI against explicit baselines (burnt
# pixels in the same perimeters, all perimeter pixels, the whole study area,
# >= 1 ha patches). Patches are 4-connected components at 30 m
# (area = n_px * 0.09 ha); a patch with >= 1 pixel inside a road corridor is
# dropped (corridor = road centrelines buffered 10 m).
#
# Inference: patch-level means with a bootstrap CI; pixel-level Mann-Whitney U +
# Cliff's delta vs the burnt baseline; a 3-km spatial-block MATCHED contrast
# (patch pixels vs burnt pixels in the SAME block); and an interior/edge split.
#
# Inputs:  TempMoist_combined.tif (CHRI), vegForm_30m.tif, FESM1920_clipped.tif,
#          Uburnt_analysis_layer_cleaned.shp, Fire_perimeters...shp,
#          RoadSegment_clipped.shp
# Outputs: ./outputs/ (tif, csv, png, json)
# =============================================================================
import os, sys, time, json, subprocess
import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr
from scipy import ndimage, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

gdal.UseExceptions(); ogr.UseExceptions()

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

SD   = "/media/patrick/Patricks_HD/Northern_rivers_NESP/Spatial_data"
BASE = f"{SD}/Remotely_sensed_datasets/Refugia_analysis"
HERE = f"{BASE}/after_review_analyses/unburnt_small_patches"
OUT  = f"{HERE}/outputs/a9_small_unburnt_patches"
CACHE = f"{BASE}/after_review_analyses/postfire_chri/outputs/a1b_fire_area_chri/interior_refugia"
os.makedirs(OUT, exist_ok=True)

SHP_UNBURNT = f"{BASE}/after_review_analyses/withPerimeterUnburnt/oldPaperUnburnt/Uburnt_analysis_layer_cleaned.shp"
SHP_PERIM   = f"{SD}/Other_datasets/Our_fire_severity/Fire_perimeters_for_forests_and_woodlands.shp"
SHP_ROADS   = f"{SD}/Other_datasets/Roads/RoadSegment_clipped.shp"
CHRI_PUB    = f"{BASE}/Final_decile_layers/TempMoist_combined.tif"
VEGFORM     = f"{BASE}/NDMI_2000_2025_dataset/vegForm_30m.tif"
FESM        = f"{BASE}/Final_decile_layers/fire_severity_comparison/warped_fesm_tifs/FESM1920_clipped.tif"
PCTID       = f"{BASE}/NDMI_2000_2025_dataset/PCTID_30m.tif"

HA_PER_PX   = 0.09        # 30 m px
CHRI_THR    = 18          # paper's refugia threshold
ROAD_BUFFER = (10, 30)    # m; primary = 10 m, sensitivity = 30 m
PATCH_MIN_PX = 2          # single-pixel (0.09 ha) speckle excluded from the primary group
BLOCK_PX    = 100         # 3 km blocks
SEED        = 20261210
SPAT_UNBURNT = (1671000, -3585200, 1897700, -3306900)   # EPSG:3112

EPS = 1e-6   # guards against float equality on 0.09 ha single-pixel area
SIZE_CLASSES = [("0.09 ha (1 px speckle)", 0.0, 0.09 + EPS),
                ("0.09-0.3 ha",  0.09 + EPS, 0.3),
                ("0.3-0.5 ha",   0.3,  0.5),
                ("0.5-1 ha",     0.5,  1.0),
                ("1-10 ha",      1.0,  10.0),
                ("10-100 ha",    10.0, 100.0),
                (">=100 ha",     100.0, 1e12)]

# -----------------------------------------------------------------------------
def read_band(path, dt=None):
    ds = gdal.Open(path)
    a = ds.GetRasterBand(1).ReadAsArray(buf_type=dt) if dt else ds.GetRasterBand(1).ReadAsArray()
    return ds, a

def rasterize_vector(src_shp, out_tif, gt, proj, W, H, spat=None, where=None, label=""):
    """Reproject src_shp to EPSG:28356 and burn value 1 onto the 30 m grid (cached)."""
    if os.path.exists(out_tif):
        ds = gdal.Open(out_tif); a = ds.GetRasterBand(1).ReadAsArray(); ds = None
        log(f"cached raster {os.path.basename(out_tif)}: {int((a==1).sum()):,} px")
        return a
    tmp = f"/tmp/opencode/a9_{label}_28356.shp"
    os.makedirs("/tmp/opencode", exist_ok=True)
    cmd = ["ogr2ogr", "-f", "ESRI Shapefile", "-t_srs", "EPSG:28356"]
    if spat:  cmd += ["-spat", *[str(v) for v in spat]]
    if where: cmd += ["-where", where]
    cmd += [tmp, src_shp]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    drv = gdal.GetDriverByName("GTiff")
    dst = drv.Create(out_tif, W, H, 1, gdal.GDT_Byte, options=["COMPRESS=DEFLATE", "TILED=YES"])
    dst.SetGeoTransform(gt); dst.SetProjection(proj)
    vds = ogr.Open(tmp); ly = vds.GetLayer()
    gdal.RasterizeLayer(dst, [1], ly, burn_values=[1])
    dst.FlushCache(); dst = None; ly = None; vds = None
    for ext in ("", ".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj"):
        p = tmp + ext
        if os.path.exists(p): os.remove(p)
    ds = gdal.Open(out_tif); a = ds.GetRasterBand(1).ReadAsArray(); ds = None
    log(f"rasterised {os.path.basename(out_tif)}: {int((a==1).sum()):,} px")
    return a

def rasterize_roads(gt, proj, W, H, buffer_m):
    """Road centrelines -> projected, buffered by buffer_m, burned to 1 (cached)."""
    out_tif = f"{OUT}/a9_roads_buffer{buffer_m}m.tif"
    if os.path.exists(out_tif):
        ds = gdal.Open(out_tif); a = ds.GetRasterBand(1).ReadAsArray(); ds = None
        log(f"cached road raster ({buffer_m} m): {int((a==1).sum()):,} px")
        return a
    # bounding box of the analysis grid, in EPSG:4326, for the clip
    xs = [gt[0], gt[0] + gt[1] * W]; ys = [gt[3], gt[3] + gt[5] * H]
    s = osr.SpatialReference(); s.ImportFromEPSG(28356)
    t = osr.SpatialReference(); t.ImportFromEPSG(4326)
    ct = osr.CoordinateTransformation(s, t)
    # GDAL returns geographic coordinates as (lat, lon) for EPSG:4326 default axis order
    lonlat = [ct.TransformPoint(x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))]
    lons = [p[1] for p in lonlat]; lats = [p[0] for p in lonlat]
    lon0, lon1 = min(lons), max(lons)
    lat0, lat1 = min(lats), max(lats)
    log(f"road clip (lon {lon0:.3f}..{lon1:.3f}, lat {lat0:.3f}..{lat1:.3f})")
    pad = 0.05
    tmp = "/tmp/opencode/a9_roads_28356.shp"
    os.makedirs("/tmp/opencode", exist_ok=True)
    cmd = ["ogr2ogr", "-f", "ESRI Shapefile", "-t_srs", "EPSG:28356",
           "-spat", str(lon0 - pad), str(lat0 - pad), str(lon1 + pad), str(lat1 + pad),
           tmp, SHP_ROADS]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    src = ogr.Open(tmp); sly = src.GetLayer()
    log(f"road features in grid: {sly.GetFeatureCount():,}; buffering {buffer_m} m ...")
    drv = gdal.GetDriverByName("GTiff")
    dst = drv.Create(out_tif, W, H, 1, gdal.GDT_Byte, options=["COMPRESS=DEFLATE", "TILED=YES"])
    dst.SetGeoTransform(gt); dst.SetProjection(proj)
    mem_drv = ogr.GetDriverByName("MEM")
    n_ok = n_bad = 0
    CHUNK = 2000
    def flush(batch):
        """Burn one chunk of buffered corridors, then discard the chunk's memory layer."""
        if not batch: return
        mem = mem_drv.CreateDataSource("")          # one throwaway layer per chunk
        mly = mem.CreateLayer("roads_buf", srs=osr.SpatialReference(), geom_type=ogr.wkbPolygon)
        defs = mly.GetLayerDefn()
        for g in batch:
            feat = ogr.Feature(defs); feat.SetGeometry(g); mly.CreateFeature(feat); feat = None
        gdal.RasterizeLayer(dst, [1], mly, burn_values=[1])
        mly = None; mem = None                      # freed with the chunk
    batch = []
    sly.ResetReading()
    for f in sly:
        g = f.GetGeometryRef()
        if g is None or g.IsEmpty():
            n_bad += 1; continue
        try:
            b = g.Buffer(buffer_m)
            if b is None or b.IsEmpty():
                n_bad += 1; continue
            batch.append(b); n_ok += 1
        except Exception:
            n_bad += 1; continue
        if len(batch) >= CHUNK:
            flush(batch); batch = []
            log(f"  ...{n_ok:,} road segments burned")
    flush(batch)
    dst.FlushCache(); dst = None; sly = None; src = None
    for ext in ("", ".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj"):
        p = tmp + ext
        if os.path.exists(p): os.remove(p)
    ds = gdal.Open(out_tif); a = ds.GetRasterBand(1).ReadAsArray(); ds = None
    log(f"road mask {buffer_m} m: {int((a==1).sum()):,} px ({int((a==1).sum())*HA_PER_PX:,.0f} ha); "
        f"segments ok={n_ok:,} bad={n_bad:,}")
    return a

def cliffs_delta(x, y, max_n=2_000_000, seed=SEED):
    rng = np.random.default_rng(seed)
    if x.size > max_n: x = rng.choice(x, max_n, replace=False)
    if y.size > max_n: y = rng.choice(y, max_n, replace=False)
    r = stats.rankdata(np.concatenate([x, y]))
    nx, ny = x.size, y.size
    Ux = r[:nx].sum() - nx * (nx + 1) / 2
    return (2 * Ux - nx * ny) / (nx * ny)

def boot_mean_ci(v, n=5000, seed=SEED):
    if v.size < 2: return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    bs = v[idx].mean(axis=1)
    return tuple(np.percentile(bs, [2.5, 97.5]))

def patch_summary(lab_ids, chri_vals, area, name, chri_thr=CHRI_THR):
    """Patch-level summary. lab_ids/area per patch, chri_vals = dict mean per patch."""
    m = lab_ids["mean"]                      # patch mean CHRI (nan where no valid px)
    ok = np.isfinite(m)
    v = m[ok]
    n_px = lab_ids["npx"][ok]
    a = area[ok]
    out = dict(group=name, n_patches=int(ok.sum()),
               area_ha=round(float(a.sum()), 1),
               median_patch_ha=round(float(np.median(a)), 3) if ok.sum() else np.nan,
               mean_patch_chri=round(float(v.mean()), 2) if v.size else np.nan,
               sd_patch_chri=round(float(v.std(ddof=1)), 2) if v.size > 1 else np.nan,
               median_patch_chri=round(float(np.median(v)), 1) if v.size else np.nan,
               pct_patches_ge18=round(float((v >= chri_thr).mean()) * 100, 1) if v.size else np.nan)
    if v.size:
        lo, hi = boot_mean_ci(v)
        out.update(mean_chri_ci_lo=round(float(lo), 2), mean_chri_ci_hi=round(float(hi), 2))
    # pixel-pooled (area-weighted) statistics
    return out

def pooled_stats(px_sel, chri, vegf, name, need_veg=False):
    m = px_sel & (chri > 0)
    if need_veg: m &= (vegf > 0)
    v = chri[m]
    if v.size == 0: return dict(group=name, n_px=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(group=name, n_px=int(v.size), ha=round(v.size * HA_PER_PX, 1),
                mean=round(float(v.mean()), 2), median=float(med), q1=float(q1), q3=float(q3),
                pct_ge18=round(float((v >= CHRI_THR).mean()) * 100, 1))

# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    ds_p = gdal.Open(PCTID)
    W, H = ds_p.RasterXSize, ds_p.RasterYSize
    gt, proj = ds_p.GetGeoTransform(), ds_p.GetProjection()
    ds_p = None
    log(f"grid {W}x{H}")

    # ---- perimeters (reuse cached raster if present) --------------------------
    perim_tif = f"{CACHE}/a1c_fire_perimeters_30m.tif"
    if not os.path.exists(perim_tif):
        perim_tif = f"{OUT}/a9_fire_perimeters_30m.tif"
    perim = rasterize_vector(SHP_PERIM, perim_tif, gt, proj, W, H, label="perim")
    perim = (perim == 1)
    log(f"perimeter px: {int(perim.sum()):,} ({perim.sum()*HA_PER_PX:,.0f} ha)")

    # ---- paper unburnt (reuse cached raster if present) -----------------------
    unburnt_tif = f"{CACHE}/a1c_paper_unburnt_30m.tif"
    if not os.path.exists(unburnt_tif):
        unburnt_tif = f"{OUT}/a9_paper_unburnt_30m.tif"
    unburnt = rasterize_vector(SHP_UNBURNT, unburnt_tif, gt, proj, W, H,
                               spat=SPAT_UNBURNT, label="pubu") == 1
    log(f"paper-unburnt px: {int(unburnt.sum()):,}  inside perimeters: "
        f"{int((unburnt & perim).sum()):,} ({(unburnt & perim).sum()*HA_PER_PX:,.0f} ha)")

    # ---- rasters ---------------------------------------------------------------
    _, chri = read_band(CHRI_PUB, gdal.GDT_Byte)          # uint8, 0 = nodata, 2-20
    _, vegf = read_band(VEGFORM, gdal.GDT_Byte)
    chri_ok = chri > 0
    log(f"CHRI valid px: {int(chri_ok.sum()):,} (mean {chri[chri_ok].mean():.3f}, "
        f"%>={CHRI_THR} {100*(chri[chri_ok]>=CHRI_THR).mean():.2f})")

    # ---- roads -----------------------------------------------------------------
    road = {b: rasterize_roads(gt, proj, W, H, b) == 1 for b in ROAD_BUFFER}
    log(f"road px inside perimeters (10 m): {int((road[10] & perim).sum()):,}")

    # ---- patch delineation -----------------------------------------------------
    patch_mask = unburnt & perim
    lab, nlab = ndimage.label(patch_mask)                 # 4-connectivity
    del patch_mask
    sizes = np.bincount(lab.ravel(), minlength=nlab + 1)  # px per patch
    area_ha = sizes * HA_PER_PX
    log(f"unburnt patches inside perimeters (4-conn): {nlab:,}")

    # ---- per-patch CHRI --------------------------------------------------------
    labv = lab[chri_ok]
    sums = np.bincount(labv.ravel(), weights=chri[chri_ok].astype(np.float64), minlength=nlab + 1)
    cnts = np.bincount(labv.ravel(), minlength=nlab + 1)
    hi   = np.bincount(lab[chri_ok & (chri >= CHRI_THR)].ravel(), minlength=nlab + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pmean = sums / np.where(cnts > 0, cnts, np.nan)
    pshare18 = np.where(cnts > 0, hi / np.where(cnts > 0, cnts, 1), np.nan)
    # Exact per-patch median CHRI is computed only for the primary group, below.

    # ---- road flags ------------------------------------------------------------
    def road_flag(bm):
        hit = np.zeros(nlab + 1, dtype=bool)
        idx = np.unique(lab[bm])
        hit[idx[idx > 0]] = True
        return hit
    rf = {b: road_flag(road[b]) for b in ROAD_BUFFER}
    road_px = road[ROAD_BUFFER[0]].copy()      # pixel-level road corridor (primary)
    del road
    veg_hit = road_flag(vegf == 0)
    log(f"patches touching a 10 m road corridor: {int(rf[10][1:].sum()):,} "
        f"({area_ha[rf[10]].sum():,.0f} ha);  30 m: {int(rf[30][1:].sum()):,}; "
        f"touching non-vegetation (vegForm==0): {int(veg_hit[1:].sum()):,}")

    # ---- edge / interior -------------------------------------------------------
    outside = ~perim
    near_out = ndimage.binary_dilation(outside, structure=np.ones((3, 3), bool), iterations=1)
    edge_px = near_out & (lab > 0)
    has_edge = np.bincount(lab[edge_px].ravel(), minlength=nlab + 1) > 0
    interior = np.zeros(nlab + 1, dtype=bool); interior[1:] = ~has_edge[1:]
    log(f"interior patches (30 m surround entirely inside perimeter): {int(interior[1:].sum()):,}")

    # ---- group masks -----------------------------------------------------------
    pid = np.arange(nlab + 1)
    small_all   = (pid >= 1) & (area_ha < 1.0)
    small_prim  = small_all & (sizes >= PATCH_MIN_PX)
    collins     = small_all & (area_ha >= 0.3)
    big         = (pid >= 1) & (area_ha >= 1.0)
    groups = {
        "small <1 ha, all (roads excluded)":  small_all & ~rf[10],
        "small <1 ha, >=2 px (PRIMARY)":      small_prim & ~rf[10],
        "small 0.3-1 ha (Collins band)":       collins & ~rf[10],
        "small <1 ha, >=2 px, road buffer 30 m": small_prim & ~rf[30],
        "small <1 ha, >=2 px, vegForm>0 only":  small_prim & ~veg_hit,
        "1-px speckle <0.09 ha (roads excl.)": small_all & (sizes == 1) & ~rf[10],
        "large >=1 ha (roads excluded)":       big & ~rf[10],
    }
    rows = []
    for name, sel in groups.items():
        ids = np.where(sel)[0]
        rows.append(dict(group=name,
                         n_patches=int(len(ids)),
                         area_ha=round(float(area_ha[ids].sum()), 1),
                         median_patch_ha=round(float(np.median(area_ha[ids])), 3) if len(ids) else np.nan,
                         mean_patch_chri=round(float(np.nanmean(pmean[ids])), 3),
                         sd_patch_chri=round(float(np.nanstd(pmean[ids], ddof=1)), 2) if len(ids) > 1 else np.nan,
                         median_patch_chri=round(float(np.nanmedian(pmean[ids])), 1),
                         pct_patches_ge18=round(float(np.nanmean(pmean[ids] >= CHRI_THR)) * 100, 1),
                         px_area_weighted_mean=round(float(np.average(pmean[ids][np.isfinite(pmean[ids])],
                                                                      weights=sizes[ids][np.isfinite(pmean[ids])])), 3),
                         px_pct_ge18=round(float(np.nansum(hi[ids]) / max(np.nansum(cnts[ids]), 1)) * 100, 1)))
        ids_ok = ids[np.isfinite(pmean[ids])]
        if ids_ok.size:
            lo, hi_ci = boot_mean_ci(pmean[ids_ok])
            rows[-1]["mean_patch_chri_ci"] = f"{lo:.2f}-{hi_ci:.2f}"
    gtab = pd.DataFrame(rows)
    log("patch-level CHRI by size group (roads excluded):")
    log(gtab.to_string(index=False))
    gtab.to_csv(f"{OUT}/a9_patch_chri_by_size.csv", index=False)

    # ---- size-class detail -----------------------------------------------------
    srows = []
    for name, lo_ha, hi_ha in SIZE_CLASSES:
        for tag, sel in (("roads excluded", ~rf[10]), ("roads included", np.ones(nlab + 1, bool))):
            ids = np.where((pid >= 1) & (area_ha >= lo_ha) & (area_ha < hi_ha) & sel)[0]
            if not len(ids): 
                srows.append(dict(size_class=name, road_treatment=tag, n_patches=0))
                continue
            srows.append(dict(size_class=name, road_treatment=tag, n_patches=int(len(ids)),
                              area_ha=round(float(area_ha[ids].sum()), 1),
                              mean_patch_chri=round(float(np.nanmean(pmean[ids])), 3),
                              median_patch_chri=round(float(np.nanmedian(pmean[ids])), 1),
                              pct_patches_ge18=round(float(np.nanmean(pmean[ids] >= CHRI_THR)) * 100, 1),
                              px_pct_ge18=round(float(np.nansum(hi[ids]) / max(np.nansum(cnts[ids]), 1)) * 100, 1)))
    stab = pd.DataFrame(srows)
    stab.to_csv(f"{OUT}/a9_size_class_detail.csv", index=False)
    log("size-class detail (roads excluded):")
    log(stab[stab.road_treatment == "roads excluded"].to_string(index=False))

    # ---- primary group: exact per-patch medians + interior/edge split ----------
    prim_ids = np.where(groups["small <1 ha, >=2 px (PRIMARY)"])[0]
    labp = np.isin(lab, prim_ids) & chri_ok
    log(f"primary-group pixels with valid CHRI: {int(labp.sum()):,}")
    prim_px_vals = chri[labp]
    log(f"primary-group pixel mean CHRI {prim_px_vals.mean():.3f} "
        f"(median {np.median(prim_px_vals):.0f}, %>={CHRI_THR} {(prim_px_vals>=CHRI_THR).mean()*100:.1f})")

    iou = interior[prim_ids]; n_int, n_edge = int(iou.sum()), int((~iou).sum())
    log(f"primary group: interior patches n={n_int:,}, edge patches n={n_edge:,}; "
        f"interior share of patch area {area_ha[prim_ids][iou].sum()/area_ha[prim_ids].sum()*100:.1f}%")
    mi = pmean[prim_ids][iou]; me = pmean[prim_ids][~iou]
    mi = mi[np.isfinite(mi)]; me = me[np.isfinite(me)]
    int_edge = [dict(subset="INTERIOR (fire all around)", n_patches=n_int,
                     area_ha=round(float(area_ha[prim_ids][iou].sum()), 1),
                     mean_patch_chri=round(float(mi.mean()), 3),
                     median_patch_chri=round(float(np.median(mi)), 1),
                     pct_patches_ge18=round(float((mi >= CHRI_THR).mean()) * 100, 1)),
                dict(subset="EDGE (within 30 m of perimeter edge)", n_patches=n_edge,
                     area_ha=round(float(area_ha[prim_ids][~iou].sum()), 1),
                     mean_patch_chri=round(float(me.mean()), 3),
                     median_patch_chri=round(float(np.median(me)), 1),
                     pct_patches_ge18=round(float((me >= CHRI_THR).mean()) * 100, 1))]
    if mi.size >= 2 and me.size >= 2:
        u, p = stats.mannwhitneyu(mi, me, alternative="two-sided")
        int_edge.append(dict(subset="interior vs edge Mann-Whitney", n_interior=mi.size,
                             n_edge=me.size, mannwhitney_p=float(p),
                             cliffs_delta=round(float(cliffs_delta(mi, me)), 3)))
    pd.DataFrame(int_edge).to_csv(f"{OUT}/a9_primary_interior_vs_edge.csv", index=False)
    log(pd.DataFrame(int_edge).to_string(index=False))

    # ---- size -> CHRI trend inside the small end -------------------------------
    small_ids = np.where(small_all & ~rf[10] & (sizes >= PATCH_MIN_PX))[0]
    sm_ok = small_ids[np.isfinite(pmean[small_ids])]
    rho, prho = stats.spearmanr(np.log10(area_ha[sm_ok]), pmean[sm_ok])
    trend_small = dict(analysis="Spearman: log10(patch area) vs patch mean CHRI, patches < 1 ha "
                                "and >= 2 px, roads excluded",
                       n_patches=int(sm_ok.size), rho=round(float(rho), 3), p_value=float(prho),
                       mean_chri_small_half=round(float(np.nanmean(pmean[sm_ok][area_ha[sm_ok] < 0.5])), 3),
                       mean_chri_large_half=round(float(np.nanmean(pmean[sm_ok][area_ha[sm_ok] >= 0.5])), 3))

    log(f"within <1 ha patches (roads excluded): Spearman rho(log10 area, patch mean CHRI) "
        f"= {rho:.3f} (p = {prho:.3g}, n = {sm_ok.size:,}); "
        f"mean CHRI <0.5 ha {trend_small['mean_chri_small_half']} vs >=0.5 ha "
        f"{trend_small['mean_chri_large_half']}")

    # ---- baselines -------------------------------------------------------------
    base_rows = [pooled_stats(np.ones((H, W), bool), chri, vegf, "whole study area (CHRI valid)")]
    base_rows.append(pooled_stats(perim, chri, vegf, "all pixels inside fire perimeters"))
    # burnt / FESM severity groups inside the perimeters, read in row blocks
    ds_f = gdal.Open(FESM)
    Wf, Hf = ds_f.RasterXSize, ds_f.RasterYSize
    assert (Wf, Hf) == (W, H), "FESM grid mismatch"
    acc = {k: [0, 0.0, np.zeros(21, dtype=np.int64)] for k in
           ("burnt_in_perim", "fesm2", "fesm3", "fesm4", "fesm5")}
    bs = 800
    for i in range(0, H, bs):
        h = min(bs, H - i)
        fa = ds_f.GetRasterBand(1).ReadAsArray(0, i, W, h).astype(np.int16)
        ca = chri[i:i + h]
        pm = perim[i:i + h] & (ca > 0)
        for key, cond in (("burnt_in_perim", fa >= 2), ("fesm2", fa == 2), ("fesm3", fa == 3),
                          ("fesm4", fa == 4), ("fesm5", fa == 5)):
            m = pm & cond
            v = ca[m]
            a = acc[key]; a[0] += v.size; a[1] += float(v.sum())
            a[2] += np.bincount(v, minlength=21)
        fa = ca = pm = None
    ds_f = None
    for key, label in (("burnt_in_perim", "BURNT pixels inside perimeters (FESM >= 2)"),
                       ("fesm2", "FESM 2 (low) inside perimeters"),
                       ("fesm3", "FESM 3 (medium-low) inside perimeters"),
                       ("fesm4", "FESM 4 (medium-high) inside perimeters"),
                       ("fesm5", "FESM 5 (high) inside perimeters")):
        n, s, hh = acc[key]
        cum = np.cumsum(hh)
        med = next(float(k) for k in range(21) if cum[k] >= n / 2)
        p18 = hh[CHRI_THR:].sum() / n * 100
        base_rows.append(dict(group=label, n_px=int(n), ha=round(n * HA_PER_PX, 1),
                              mean=round(s / n, 2), median=med, pct_ge18=round(p18, 1)))
    btab = pd.DataFrame(base_rows)
    btab.to_csv(f"{OUT}/a9_baseline_chri.csv", index=False)
    log("baseline CHRI distributions:")
    log(btab.to_string(index=False))

    # ---- contrasts: primary small-patch pixels vs baselines --------------------
    con = []
    for key, label in (("burnt_in_perim", "burnt pixels inside perimeters (FESM >= 2)"),
                       ("fesm2", "low-severity burnt pixels (FESM 2)"),
                       ("fesm5", "high-severity burnt pixels (FESM 5)")):
        n, s, hh = acc[key]
        y = np.repeat(np.arange(21, dtype=np.uint8), hh)   # exact multiset of pixel CHRI values
        x = prim_px_vals
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        con.append(dict(contrast=f"small unburnt patch pixels (< 1 ha, roads excluded) vs {label}",
                        n_small_px=int(x.size), n_baseline_px=int(y.size),
                        mean_small=round(float(x.mean()), 2), mean_baseline=round(float(y.mean()), 2),
                        median_small=float(np.median(x)), median_baseline=float(np.median(y)),
                        pct18_small=round(float((x >= CHRI_THR).mean()) * 100, 1),
                        pct18_baseline=round(float((y >= CHRI_THR).mean()) * 100, 1),
                        mannwhitney_p=float(p), cliffs_delta=round(float(cliffs_delta(x, y)), 3)))
    ctab = pd.DataFrame(con)
    ctab.to_csv(f"{OUT}/a9_contrasts_vs_baselines.csv", index=False)
    log("pixel-level contrasts:")
    log(ctab.to_string(index=False))

    # ---- 3-km block-matched contrast (within-landscape) ------------------------
    nbx = int(np.ceil(W / BLOCK_PX)); nby = int(np.ceil(H / BLOCK_PX))
    bid = ((np.arange(H)[:, None] // BLOCK_PX) * nbx + (np.arange(W)[None, :] // BLOCK_PX))
    bid_small = bid[labp]
    n_small_blk = np.bincount(bid_small.ravel(), minlength=nbx * nby)
    s_small = np.bincount(bid_small.ravel(), weights=chri[labp].astype(np.float64), minlength=nbx * nby)
    # burnt pixels inside the perimeters, block-aggregated (re-read FESM in blocks)
    ds_f = gdal.Open(FESM)
    n_burn_blk = np.zeros(nbx * nby, dtype=np.int64); s_burn_blk = np.zeros(nbx * nby)
    for i in range(0, H, bs):
        h = min(bs, H - i)
        fa = ds_f.GetRasterBand(1).ReadAsArray(0, i, W, h).astype(np.int16)
        ca = chri[i:i + h]
        m = perim[i:i + h] & (ca > 0) & (fa >= 2)
        bb = bid[i:i + h][m]
        n_burn_blk += np.bincount(bb.ravel(), minlength=nbx * nby)
        s_burn_blk += np.bincount(bb.ravel(), weights=ca[m].astype(np.float64), minlength=nbx * nby)
        fa = ca = m = bb = None
    ds_f = None
    ok_b = (n_small_blk >= 5) & (n_burn_blk >= 20)
    mb = s_small[ok_b] / n_small_blk[ok_b]
    bb_ = s_burn_blk[ok_b] / n_burn_blk[ok_b]
    d = mb - bb_
    w_p = stats.wilcoxon(d).pvalue if d.size else np.nan
    block_res = dict(analysis=f"3-km block-matched contrast (block >= 5 small-patch px and >= 20 burnt px): "
                              f"mean CHRI of small unburnt patch pixels minus mean CHRI of burnt pixels "
                              f"in the SAME block",
                     n_blocks=int(d.size), mean_diff=round(float(d.mean()), 3),
                     median_diff=round(float(np.median(d)), 3),
                     pct_blocks_positive=round(float((d > 0).mean()) * 100, 1),
                     wilcoxon_p=float(w_p),
                     block_mean_small=round(float(mb.mean()), 2), block_mean_burnt=round(float(bb_.mean()), 2))
    pd.DataFrame([block_res]).to_csv(f"{OUT}/a9_block_matched_contrast.csv", index=False)
    log(f"3-km block-matched: n={block_res['n_blocks']:,} blocks, mean diff "
        f"{block_res['mean_diff']:+.3f} (block mean small {block_res['block_mean_small']} vs burnt "
        f"{block_res['block_mean_burnt']}), {block_res['pct_blocks_positive']}% of blocks positive, "
        f"Wilcoxon p = {w_p:.3g}")
    del bid, bid_small, n_small_blk, s_small, n_burn_blk, s_burn_blk

    # ---- sensitivity: source-attribute size (< 1 ha) patch set -----------------
    src_small_tif = f"{OUT}/a9_paper_unburnt_srcarea_lt1ha_30m.tif"
    if os.path.exists(src_small_tif): os.remove(src_small_tif)
    src_small = rasterize_vector(SHP_UNBURNT, src_small_tif, gt, proj, W, H,
                                 spat=SPAT_UNBURNT, where="(area_ha >= 0.05) AND (area_ha < 1)",
                                 label="srcsmall") == 1
    lab2, nlab2 = ndimage.label(src_small & perim)
    sz2 = np.bincount(lab2.ravel(), minlength=nlab2 + 1)
    labv2 = lab2[chri_ok & (lab2 > 0)]
    s2 = np.bincount(labv2.ravel(), weights=chri[chri_ok & (lab2 > 0)].astype(np.float64), minlength=nlab2 + 1)
    c2 = np.bincount(labv2.ravel(), minlength=nlab2 + 1)
    pm2 = np.where(c2 > 0, s2 / np.where(c2 > 0, c2, 1), np.nan)
    hit2 = np.zeros(nlab2 + 1, dtype=bool)
    h2 = np.unique(lab2[road_px]); hit2[h2[h2 > 0]] = True      # road-adjacent patches
    ids2 = np.where((np.arange(nlab2 + 1) >= 1) & (c2 > 0) & ~hit2)[0]
    sens_src = dict(analysis="sensitivity: patches sized by the SOURCE polygon attribute "
                             "(0.05 <= area_ha < 1 in Uburnt_analysis_layer_cleaned.dbf), rasterised "
                             "and labelled inside the perimeters (road exclusion applied via the "
                             "primary raster patches where they overlap)",
                    n_patches=int(len(ids2)),
                    mean_patch_chri=round(float(np.nanmean(pm2[ids2])), 3),
                    median_patch_chri=round(float(np.nanmedian(pm2[ids2])), 1))
    pd.DataFrame([sens_src]).to_csv(f"{OUT}/a9_sensitivity_source_area.csv", index=False)
    log(f"source-attribute sensitivity (0.05-1 ha polygons): {sens_src}")
    del lab2, sz2, labv2, s2, c2, pm2, hit2, src_small

    # ---- small vs large unburnt patches (size contrast) ------------------------
    ids_lg = np.where(big & ~rf[10])[0]
    lab_lg = np.isin(lab, ids_lg)          # large unburnt patch pixels
    lab_sm = labp.copy()
    vs = [dict(contrast="small unburnt patches (>=2 px, <1 ha) vs large unburnt patches (>=1 ha)",
               n_small_px=int(lab_sm.sum()), n_large_px=int((lab_lg & chri_ok).sum()),
               mean_small_px=round(float(chri[lab_sm].mean()), 3),
               mean_large_px=round(float(chri[lab_lg & chri_ok].mean()), 3),
               mean_small_patch=round(float(np.nanmean(pmean[prim_ids])), 3),
               mean_large_patch=round(float(np.nanmean(pmean[np.where(big & ~rf[10])[0]])), 3))]
    xs = pmean[prim_ids]; xs = xs[np.isfinite(xs)]
    ys = pmean[np.where(big & ~rf[10])[0]]; ys = ys[np.isfinite(ys)]
    u, p = stats.mannwhitneyu(xs, ys, alternative="two-sided")
    vs[0].update(patch_mannwhitney_p=float(p), patch_cliffs_delta=round(float(cliffs_delta(xs, ys)), 3))
    pd.DataFrame(vs).to_csv(f"{OUT}/a9_small_vs_large_patches.csv", index=False)
    log("small vs large unburnt patches:")
    log(pd.DataFrame(vs).to_string(index=False))

    # ---- SENSITIVITY: same analysis with the FESM-derived unburnt mask ----------
    # Repeat the small-patch analysis with the unburnt mask taken from FESM1920
    # class 0 instead of the paper's mapping, to check the result does not hinge
    # on the unburnt product.
    ds_f = gdal.Open(FESM)
    fesm_unburn_all = np.zeros((H, W), dtype=bool)
    for i in range(0, H, bs):
        h = min(bs, H - i)
        fa = ds_f.GetRasterBand(1).ReadAsArray(0, i, W, h).astype(np.int16)
        fesm_unburn_all[i:i + h] = (fa == 0)
        fa = None
    ds_f = None
    labf, nlabf = ndimage.label(fesm_unburn_all & perim)
    szf = np.bincount(labf.ravel(), minlength=nlabf + 1)
    lvf = labf[chri_ok]
    sf = np.bincount(lvf.ravel(), weights=chri[chri_ok].astype(np.float64), minlength=nlabf + 1)
    cf = np.bincount(lvf.ravel(), minlength=nlabf + 1)
    pmf = np.where(cf > 0, sf / np.where(cf > 0, cf, 1), np.nan)
    hitf = np.zeros(nlabf + 1, dtype=bool)
    hf = np.unique(labf[road_px]); hitf[hf[hf > 0]] = True
    sel_f = np.where((np.arange(nlabf + 1) >= 1) & (szf >= PATCH_MIN_PX) &
                     (szf * HA_PER_PX < 1.0) & ~hitf)[0]
    vf = pmf[sel_f]; vf = vf[np.isfinite(vf)]
    fesm_sens = dict(analysis="sensitivity: identical small-patch analysis (>=2 px, <1 ha, "
                              "road-adjacent dropped) but with the unburnt mask taken from "
                              "FESM1920 class 0 instead of the paper's unburnt mapping",
                     n_patches=int(len(sel_f)),
                     area_ha=round(float((szf[sel_f] * HA_PER_PX).sum()), 1),
                     mean_patch_chri=round(float(vf.mean()), 3),
                     median_patch_chri=round(float(np.median(vf)), 1),
                     pct_patches_ge18=round(float((vf >= CHRI_THR).mean()) * 100, 1))
    pd.DataFrame([fesm_sens]).to_csv(f"{OUT}/a9_sensitivity_fesm_unburnt.csv", index=False)
    log(f"FESM-unburnt sensitivity (<1 ha patches, roads excluded): {fesm_sens}")
    del fesm_unburn_all, labf, szf, lvf, sf, cf, pmf, hitf

    # ---- figure ----------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    ex = stab[(stab.road_treatment == "roads excluded") & (stab.n_patches > 0)]
    ax[0].bar(range(len(ex)), ex.mean_patch_chri, color="#2c7fb8",
              edgecolor="k", linewidth=.5)
    ax[0].axhline(float(btab.loc[btab.group == "whole study area (CHRI valid)", "mean"].iloc[0]),
                  ls="--", c="grey", label=f"study area mean {btab.loc[btab.group=='whole study area (CHRI valid)','mean'].iloc[0]}")
    ax[0].axhline(float(btab.loc[btab.group == "BURNT pixels inside perimeters (FESM >= 2)", "mean"].iloc[0]),
                  ls="--", c="#d95f02", label=f"burnt-in-perimeter mean {btab.loc[btab.group=='BURNT pixels inside perimeters (FESM >= 2)','mean'].iloc[0]}")
    ax[0].axhline(CHRI_THR, ls=":", c="darkgreen", label=f"CHRI >= {CHRI_THR} refugia threshold")
    ax[0].set_xticks(range(len(ex))); ax[0].set_xticklabels(ex.size_class, rotation=45, ha="right")
    ax[0].set_ylabel("mean CHRI of unburnt patch"); ax[0].set_ylim(0, 21)
    ax[0].set_title("Published CHRI of unburnt patches by size\n(inside 2019-20 perimeters, road-adjacent patches removed)")
    ax[0].legend(fontsize=7); ax[0].grid(axis="y", alpha=.3)
    ax[1].bar(range(len(ex)), ex.px_pct_ge18, color="#7570b3", edgecolor="k", linewidth=.5)
    ax[1].axhline(float(btab.loc[btab.group == "whole study area (CHRI valid)", "pct_ge18"].iloc[0]),
                  ls="--", c="grey", label=f"study area {btab.loc[btab.group=='whole study area (CHRI valid)','pct_ge18'].iloc[0]}%")
    ax[1].set_xticks(range(len(ex))); ax[1].set_xticklabels(ex.size_class, rotation=45, ha="right")
    ax[1].set_ylabel("% of patch pixels CHRI >= 18"); ax[1].set_ylim(0, 45)
    ax[1].set_title("Share of within-fire unburnt patch area that is\nrefugia-grade (CHRI >= 18)")
    ax[1].legend(fontsize=7); ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/a9_fig_small_patch_chri.png", dpi=150); plt.close(fig)

    # ---- small-patch mask export (mapping / figure support) --------------------
    drv = gdal.GetDriverByName("GTiff")
    dst = drv.Create(f"{OUT}/a9_small_unburnt_patch_mask.tif", W, H, 1, gdal.GDT_Byte,
                     options=["COMPRESS=DEFLATE", "TILED=YES"])
    dst.SetGeoTransform(gt); dst.SetProjection(proj)
    # ---- outarr: 1 = unburnt < 1 ha, 2 = unburnt >= 1 ha, 3 = road-adjacent ----
    lv = np.where(lab.ravel() > 0,
                  np.where(area_ha[lab.ravel()] < 1.0, 1, 2), 0).reshape(H, W)
    lv[(lab > 0) & road_px] = 3                                # road-adjacent, excluded
    outarr = lv
    dst.GetRasterBand(1).WriteArray(outarr); dst.FlushCache(); dst = None

    # ---- summary ---------------------------------------------------------------
    prim = gtab[gtab.group == "small <1 ha, >=2 px (PRIMARY)"].iloc[0].to_dict()
    summary = dict(seed=SEED, definition=dict(unburnt_source="paper unburnt polygons (Mackey et al. 2021 method)",
                                              patch_rule="4-connected component at 30 m, area = n_px*0.09 ha",
                                              road_exclusion=f"patches touching a {ROAD_BUFFER[0]} m road corridor dropped",
                                              primary_group="unburnt patches inside perimeter, 2 px <= size, area < 1 ha",
                                              chri_threshold=CHRI_THR),
                   n_patches_in_perimeters=int(nlab),
                   area_in_perimeters_ha=round(float(area_ha[1:].sum()), 1),
                   primary_group=prim,
                   size_class_detail=stab[stab.road_treatment == "roads excluded"].to_dict("records"),
                   baselines=btab.to_dict("records"),
                   contrasts=ctab.to_dict("records"),
                   block_matched=block_res, interior_edge=int_edge,
                   size_contrast=vs, trend_small=trend_small, source_area_sensitivity=sens_src,
                   fesm_unburnt_sensitivity=fesm_sens,
                   road_exclusion=dict(n_patches_dropped=int(rf[ROAD_BUFFER[0]][1:].sum()),
                                       area_ha_dropped=round(float(area_ha[rf[ROAD_BUFFER[0]]].sum()), 1),
                                       pct_of_in_perimeter_unburnt_area=round(
                                           float(area_ha[rf[ROAD_BUFFER[0]]].sum() /
                                                 area_ha[1:].sum()) * 100, 1),
                                       buffer_m=ROAD_BUFFER[0]),
                   runtime_s=round(time.time() - t0, 1))
    json.dump(summary, open(f"{OUT}/a9_summary.json", "w"), indent=2, default=float)
    log(f"DONE in {time.time()-t0:.0f}s. Outputs in {OUT}")

if __name__ == "__main__":
    main()
