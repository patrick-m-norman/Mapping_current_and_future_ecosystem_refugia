#!/usr/bin/env python3
# =============================================================================
# Pixel-weighted severity descriptives by vegetation formation and CHRI
# category, with a monotonicity check. Writes pixel-weighted means and
# proportions per formation x category for comparison with the block-weighted
# inference means.
# =============================================================================
import os, time, json
import numpy as np
from osgeo import gdal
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
BLOCK_PX = 100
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


def main():
    chri, W, H = rd(CHRI_F)
    chri = chri.astype(np.int16)
    maxsev = np.zeros((H, W), dtype=np.int16)
    has = np.zeros((H, W), dtype=bool)
    for fn in FESM_ORDER:
        a, w, h = rd(os.path.join(FESM_DIR, fn))
        v = a != FESM_NODATA
        has |= v
        maxsev = np.where(v, np.maximum(maxsev, np.where(v, a, 0).astype(np.int16)), maxsev)
        del a, v
    veg, w, h = rd(VEGF_F)
    veg = np.where(veg > 0, veg, 0).astype(np.int16)
    frame = (chri >= 2) & (chri <= 20) & has & (maxsev >= 2)
    log(f"burnt frame {int(frame.sum()):,}")

    ncb = int(np.ceil(W / BLOCK_PX))
    yy, xx = np.indices((H, W))
    bid = ((yy // BLOCK_PX) * ncb + (xx // BLOCK_PX)).astype(np.int64)

    rows = []
    for vf in sorted(set(veg.ravel()[frame.ravel()].tolist())):
        m = frame & (veg == vf)
        cv, sv, bv = chri.ravel()[m.ravel()], maxsev.ravel()[m.ravel()].astype(float), \
            bid.ravel()[m.ravel()]
        name = VEGFULL.get(int(vf), str(vf))
        for cn, lo, hi in CATS:
            s = (cv >= lo) & (cv <= hi)
            if s.sum() == 0:
                rows.append(dict(vegform=int(vf), formation=name, cat=cn, n_burnt=0,
                                 mean_px=np.nan, p_ge4=np.nan, p_low=np.nan,
                                 n_blocks_with_px=0))
                continue
            rows.append(dict(vegform=int(vf), formation=name, cat=cn,
                             n_burnt=int(s.sum()),
                             mean_px=round(float(sv[s].mean()), 4),
                             p_ge4=round(float((sv[s] >= 4).mean()), 4),
                             p_low=round(float((sv[s] <= 3).mean()), 4),
                             n_blocks_with_px=int(len(set(bv[s].tolist())))))
    pxw = pd.DataFrame(rows)
    pxw.to_csv(f"{OUT}/a7b_pixelweighted_by_formation_category.csv", index=False)
    log("\nPIXEL-WEIGHTED mean severity")
    log("\n" + pxw.pivot(index="formation", columns="cat", values="mean_px").to_string())
    log("\nPIXEL-WEIGHTED P(severity >= medium-high)")
    log("\n" + pxw.pivot(index="formation", columns="cat", values="p_ge4").to_string())
    log("\nburnt pixels")
    log("\n" + pxw.pivot(index="formation", columns="cat", values="n_burnt").to_string())
    log("\nblocks containing >=1 burnt px in the category")
    log("\n" + pxw.pivot(index="formation", columns="cat", values="n_blocks_with_px").to_string())

    # monochromaticity check: is mean_px monotone decreasing across categories?
    piv = pxw.pivot(index="formation", columns="cat", values="mean_px")
    piv = piv[[c for c in ["2-11", "12-17", "18-20"] if c in piv.columns]]
    mono = piv.apply(lambda r: bool(r["18-20"] < r["12-17"] < r["2-11"]), axis=1)
    log("\nmonotone decline low>med>high? " +
        "; ".join(f"{i}: {v}" for i, v in mono.items()))
    log("\nchange high-minus-low (pixel-weighted): " +
        "; ".join(f"{i}: {r['18-20'] - r['2-11']:+.3f}" for i, r in piv.iterrows()))

    # ---- Grassy Woodlands: paired vs unpaired, and block-pairing diagnostics
    gw = frame & (veg == 6)
    log(f"\nGrassy Woodlands burnt px {int(gw.sum()):,}")
    for vf in [5, 6, 10]:
        m = frame & (veg == vf)
        cv, sv = chri.ravel()[m.ravel()], maxsev.ravel()[m.ravel()].astype(float)
        log(f"  vegform {vf} ({VEGFULL[vf]}): burnt {int(m.sum()):,} px; "
            f"low(2-11) {int(((cv >= 2) & (cv <= 11)).sum()):,}; "
            f"med(12-17) {int(((cv >= 12) & (cv <= 17)).sum()):,}; "
            f"high(18-20) {int((cv >= 18).sum()):,}; "
            f"mean sev overall {sv.mean():.3f}")

    with open(f"{OUT}/a7b_summary.json", "w") as f:
        json.dump(dict(pivots=dict(mean_px=piv.round(4).to_dict(),
                                    monotone_low_med_high=mono.to_dict())), f, indent=2)
    log("DONE")


if __name__ == "__main__":
    main()
