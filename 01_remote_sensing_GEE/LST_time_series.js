// ============================================================================
// LST / BRIGHTNESS-TEMPERATURE TIME SERIES — Northern Rivers habitat-refugia study
// ---------------------------------------------------------------------------
// Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
//        (Climate Risk Management). See Section 2.3 and Equation 2.
//
// PURPOSE
//   Builds the THERMAL refugia index from Landsat 8 thermal band ST_B10 over
//   2013-2025 (Landsat 8 launch onward). For each year a composite is reduced
//   to the 95th percentile of daytime surface temperature (captures peak heat)
//   and a whole-period mean of those annual composites is produced.
//
//   Two thermal products are computed for every pixel:
//     * LST      : emissivity-corrected land surface temperature (Celsius).
//     * BT_NoEm  : raw brightness temperature, i.e. the simple conversion in
//                   Equation 2 of the paper:
//                     LST = (TOA * 0.00341802 + 149.01) - 273.15
//   Pixels in perennially shaded topographic positions are masked out and
//   allocated a sentinel value, as for the NDMI product.
//
// REQUIRED USER-DEFINED VARIABLES (set in the GEE Code Editor, not here):
//   * roi               : FeatureCollection polygon of the study area.
//   * surface_radiation : uploaded raster asset of topographically-adjusted
//                         incoming short-wave radiation (Gallant et al., 2014),
//                         resampled to ~30 m, single band 'b1'.
//
// OUTPUTS (exported to Google Drive — run the tasks in the Tasks tab):
//   * Mean_Yearly_95th_Percentile_LST_WithEm_Masked.tif
//   * Mean_Yearly_95th_Percentile_BT_NoEmissivity_Masked.tif
//   * LST_Yearly_Percentile_TimeSeries_Samples.csv  (for Figure 3 boxplots)
//
// ============================================================================

// ==========================================
// USER CONFIGURATION & CONSTANTS
// ==========================================
var ROI = roi; // Study-area polygon (defined in the GEE editor)
var RADIATION_ASSET_ID = surface_radiation; // Radiation asset ID (defined in the GEE editor)

var MIN_RADIATION_THRESHOLD = 0.01; 
var LOW_RAD_VALUE = -999;           

// Thermal scaling constants (Landsat 8 ST_B10).
var THERMAL_SCALE = 0.00341802;
var KELVIN_OFFSET = 149.0;

// Load the static topographic-radiation asset once and resample to ~30 m.
var radiationBase = ee.Image(RADIATION_ASSET_ID).resample('bilinear').select('b1');

// Load the Landsat 8 Collection-2 Level-2 surface reflectance collection.
var landsatCollection = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
  .filterBounds(ROI)
  .filterMetadata('CLOUD_COVER', 'less_than', 10); // <10% cloud

// ==========================================
// HELPER FUNCTIONS
// ==========================================

/**
 * Calculates the 95th percentile for both LST (with emissivity) and BT (without).
 */
var getYearlyPercentileStats = function(year) {
  var yearStart = ee.Date.fromYMD(year, 1, 1);   
  var yearEnd   = ee.Date.fromYMD(year, 12, 31);

  // Filter collection for the specific year.
  var yearlyCol = landsatCollection.filterDate(yearStart, yearEnd);

  // Mean image of the year used to derive NDVI and emissivity (EM).
  var meanYearlyImg = yearlyCol.mean();
  var ndvi = meanYearlyImg.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var em   = ndvi.multiply(0.004).add(0.986).rename('EM');

  // Compute LST and BT for each image in the year.
  var calcStatsPerImage = function(img) {
    var thermalRaw = img.select('ST_B10').multiply(THERMAL_SCALE).add(KELVIN_OFFSET);

    // 1. Emissivity-corrected LST (Celsius).
    var lstWithEm = thermalRaw.expression(
      '(TB / (1 + (0.00115 * (TB / 1.438)) * log(em))) - 273.15', {
        'TB': thermalRaw,
        'em': em
      }).rename('LST');

    // 2. Raw brightness temperature without emissivity correction (Celsius) — Eq 2.
    var btNoEm = thermalRaw.subtract(273.15).rename('BT_NoEm');

    return img.addBands([lstWithEm, btNoEm]);
  };

  // Map over the yearly collection and reduce to the 95th percentile of both bands.
  var statsCol = yearlyCol.map(calcStatsPerImage);

  // Attach 'year' so it can be used during sampling later.
  return statsCol.select(['LST', 'BT_NoEm'])
    .reduce(ee.Reducer.percentile([95]))
    .set('year', year);
};

// ==========================================
// MAIN PROCESSING
// ==========================================

var years = [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
var yearlyPercentileMaps = [];

for (var i = 0; i < years.length; i++) {
    yearlyPercentileMaps.push(getYearlyPercentileStats(years[i]));
}

// Convert to an ImageCollection.
var yearlyPercentileCol = ee.ImageCollection.fromImages(ee.List(yearlyPercentileMaps));

// Split the collection for the two final mean products.
var lstColWithEm = yearlyPercentileCol.select('LST_p95');
var btColNoEm    = yearlyPercentileCol.select('BT_NoEm_p95');

var finalMeanLST_WithEm  = lstColWithEm.mean();
var finalMeanLST_NoEm    = btColNoEm.mean();

// ==========================================
// RADIATION MASKING
// ==========================================

var colWithRadiation = landsatCollection.filterDate('2013-01-01', '2025-12-31')
  .map(function(img) { return img.addBands(radiationBase.rename('radiation')); });

var meanRad = colWithRadiation.select('radiation').mean();

// Apply the shadow mask to both versions.
var finalLST_Allocated_WithEm  = finalMeanLST_WithEm.where(meanRad.lt(MIN_RADIATION_THRESHOLD), LOW_RAD_VALUE);
var finalLST_Allocated_NoEm    = finalMeanLST_NoEm.where(meanRad.lt(MIN_RADIATION_THRESHOLD), LOW_RAD_VALUE);

// ==========================================
// VISUALIZATION & EXPORT (SPATIAL)
// ==========================================

// --- 1. Emissivity-corrected LST ---
var visualMasked_WithEm = finalLST_Allocated_WithEm.updateMask(finalLST_Allocated_WithEm.neq(LOW_RAD_VALUE));
Map.addLayer(visualMasked_WithEm.clip(ROI), {min: 10, max: 45}, 'Clean LST (With Emissivity)');

Export.image.toDrive({
  image: finalLST_Allocated_WithEm,
  description: 'Mean_Yearly_95th_Percentile_LST_WithEm_Masked',
  scale: 30,
  region: ROI,
  fileFormat: 'GeoTIFF'
});

// --- 2. Raw brightness temperature (no emissivity) — matches Eq 2 ---
var visualMasked_NoEm = finalLST_Allocated_NoEm.updateMask(finalLST_Allocated_NoEm.neq(LOW_RAD_VALUE));
Map.addLayer(visualMasked_NoEm.clip(ROI), {min: 10, max: 45}, 'Clean BT (No Emissivity)');

Export.image.toDrive({
  image: finalLST_Allocated_NoEm,
  description: 'Mean_Yearly_95th_Percentile_BT_NoEmissivity_Masked',
  scale: 30,
  region: ROI,
  fileFormat: 'GeoTIFF'
});

// ==========================================
// TIME SERIES SAMPLING (5,000 Random Points)
// ==========================================

// 1. Generate 5,000 random points within the ROI
var samplePoints = ee.FeatureCollection.randomPoints({
  region: ROI,
  points: 5000,
  seed: 42
});

// 2. Extract values at those points for each year.
var sampleTimeSeries = yearlyPercentileCol.map(function(image) {
  var year = image.get('year');
  return image.reduceRegions({
    collection: samplePoints,
    reducer: ee.Reducer.first(),
    scale: 30
  }).map(function(feature) {
    return feature.set('year', year);
  });
}).flatten();

// 3. Filter out nulls (points on masked / no-data pixels).
var cleanedSamples = sampleTimeSeries.filter(ee.Filter.notNull(['LST_p95']));

// 4. Export the results as a CSV to Google Drive.
Export.table.toDrive({
  collection: cleanedSamples,
  description: 'LST_Yearly_Percentile_TimeSeries_Samples',
  fileFormat: 'CSV',
  selectors: ['year', 'LST_p95', 'BT_NoEm_p95', '.geo']
});

print('--- SCRIPT STATUS ---');
print('1. Spatial Export (With Emissivity) is ready in the Tasks tab.');
print('2. Spatial Export (No Emissivity/BT) is ready in the Tasks tab.');
print('3. Time Series Sampling (CSV) is ready in the Tasks tab.');
print('Note: You must click "RUN" in the Tasks tab for all three tasks to start exporting.');
