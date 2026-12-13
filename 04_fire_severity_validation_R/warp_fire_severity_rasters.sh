#!/bin/bash

eval "$(conda shell.bash hook)"
conda activate gdal_env

for file in ./fesm_tifs/*.tif; do
    [ -e "$file" ] || continue
    filename=$(basename "$file" .tif)
    echo "Processing $filename..."

    gdalwarp \
          -t_srs EPSG:28356 -tr 30 30 -r mode \
          -co NUM_THREADS=ALL_CPUS -wo NUM_THREADS=ALL_CPUS -co COMPRESS=DEFLATE -co BIGTIFF=YES \
          -te 369771.2904960999730974 6630562.1517419600859284 562311.2904960999730974 6885322.1517419600859284 \
          "$file" TEMP.tif

    # Clip the warped raster using gdal_calc
    gdal_calc.py \
      -A TEMP.tif \
      -B PCTID_30m.tif \
      --outfile="./warped_fesm_tifs/${filename}_clipped.tif" \
      --calc="(A*(B>1)) * where((A*(B>1)) <= 0, nan, 1)" \
      --overwrite \
      --co NUM_THREADS=ALL_CPUS \
      --co COMPRESS=DEFLATE

      rm -f TEMP.tif
done

rm -f TEMP.tif
