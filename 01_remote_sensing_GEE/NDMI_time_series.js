// ============================================================================
// NDMI TIME SERIES — Northern Rivers habitat-refugia study
// ---------------------------------------------------------------------------
// Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
//        (in review). See Section 2.3 and Equation 1.
//
// PURPOSE
//   Builds the MOISTURE refugia index from the Normalised Difference Moisture
//   Index (NDMI) computed over a 26-year Landsat time series:
//     NDMI = (NIR - SWIR) / (NIR + SWIR)                      [Equation 1]
//       * Landsat 7 ETM+ : NIR = SR_B4, SWIR = SR_B5
//       * Landsat 8 OLI  : NIR = SR_B5, SWIR = SR_B6
//   For each year a warm-season (Oct-Mar) composite is reduced to the 5th
//   percentile across all cloud-free scenes (captures seasonal drought and
//   avoids skewing from extreme events such as fire). A whole-period mean of
//   those annual composites is then produced.
//
//   Pixels in perennially shaded topographic positions (low incident solar
//   radiation) are masked out of the NDMI calculation because reduced sensor
//   illumination falsely depresses the moisture index; they are retained as
//   potential refugia downstream (see paper Section 2.3).
//
// REQUIRED USER-DEFINED VARIABLES (set in the GEE Code Editor, not here):
//   * region          : FeatureCollection polygon of the study area.
//   * RADIATION_ASSET_ID : uploaded raster asset of topographically-adjusted
//                          incoming short-wave radiation (Gallant et al., 2014),
//                          resampled to ~30 m, single band 'b1'.
//
// OUTPUTS (exported to Google Drive — run the tasks in the Tasks tab):
//   * NorthernRivers_NDMI_Allocated_Radiation.tif  (GeoTIFF, 30 m)
//     Whole-period mean of annual 5th-percentile NDMI; shaded pixels = -999.
//   * NorthernRivers_NDMI_TimeSeries_Samples.csv
//     Annual NDMI values at 5,000 random points (for Figure 3 boxplots).
// ============================================================================

Map.setOptions('hybrid');

// --- Configuration -----------------------------------------------------------
var MIN_RADIATION_THRESHOLD = 0.90; // MJ/m2/day; pixels below this are perennially shaded
var LOW_RAD_VALUE = -999;           // Sentinel value allocated to shaded pixels (masked downstream)

// Load the static topographic-radiation asset once and resample to ~30 m.
var radiationBase = ee.Image(RADIATION_ASSET_ID).resample('bilinear').select('b1');

// --- Cloud masking -----------------------------------------------------------
// Landsat 7 QA_PIXEL bit flags: 5 = cloud, 3 = shadow, 7 = snow/ice.
var maskL7 = function(image) {
  var qaPixel = image.select('QA_PIXEL');
  var mask = qaPixel.bitwiseAnd(1 << 5).eq(0) // Cloud
             .and(qaPixel.bitwiseAnd(1 << 3).eq(0)) // Shadow
             .and(qaPixel.bitwiseAnd(1 << 7).eq(0)); // Snow
  return image.updateMask(mask);
};

// Landsat 8 QA_PIXEL bit flags: 5 = cloud, 3 = shadow.
var maskL8 = function(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0) // Shadow
             .and(qa.bitwiseAnd(1 << 5).eq(0)); // Cloud
  return image.updateMask(mask);
};

// --- NDMI calculation (band pairs differ between sensors) --------------------
var addNDMI_L7 = function(image) {
  var ndmi = image.normalizedDifference(['SR_B4', 'SR_B5']).rename('NDMI');
  // Attach the radiation band so it is available for the final masking step.
  return image.addBands(ndmi).addBands(radiationBase.rename('radiation'));
};

var addNDMI_L8 = function(image) {
  var ndmi = image.normalizedDifference(['SR_B5', 'SR_B6']).rename('NDMI');
  return image.addBands(ndmi).addBands(radiationBase.rename('radiation'));
};

// --- Processing engine -------------------------------------------------------
var processCollection = function(collection, maskFn, addBandFn) {
  return collection.map(maskFn).map(addBandFn);
};

var allAnnual = ee.ImageCollection([]);

// --- Loop Landsat 7 (2000-2012), warm season Oct-Mar -------------------------
for (var year = 2000; year <= 2012; year++) {
  var iniDate = ee.Date.fromYMD(year, 10, 1);
  var endDate = ee.Date.fromYMD(year + 1, 3, 31);

  var col = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2')
    .filterBounds(region)
    .filterDate(iniDate, endDate)
    .filterMetadata('CLOUD_COVER', 'less_than', 10); // <10% cloud

  var processed = processCollection(col, maskL7, addNDMI_L7);

  // Reduce to the 5th percentile of NDMI for this warm season.
  var composite = processed.select('NDMI')
    .reduce(ee.Reducer.percentile([5]))
    .clip(region)
    .rename('NDMI')
    .set('year', year);

  // Mean incident radiation over the same window (used later for masking).
  var seasonalRad = processed.select('radiation').mean().clip(region);

  allAnnual = allAnnual.merge(ee.ImageCollection([composite.addBands(seasonalRad)]));
}

// --- Loop Landsat 8 (2013-2025), warm season Oct-Mar -------------------------
for (var year = 2013; year <= 2025; year++) {
  var iniDate = ee.Date.fromYMD(year, 10, 1);
  var endDate = ee.Date.fromYMD(year + 1, 3, 31);

  var col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterBounds(region)
    .filterDate(iniDate, endDate)
    .filterMetadata('CLOUD_COVER', 'less_than', 10); // <10% cloud

  var processed = processCollection(col, maskL8, addNDMI_L8);

  var composite = processed.select('NDMI')
    .reduce(ee.Reducer.percentile([5]))
    .clip(region)
    .rename('NDMI')
    .set('year', year);

  var seasonalRad = processed.select('radiation').mean().clip(region);

  allAnnual = allAnnual.merge(ee.ImageCollection([composite.addBands(seasonalRad)]));
}

// --- Final product: whole-period mean + radiation masking --------------------
var meanNDMI = allAnnual.select('NDMI').mean();
var meanRad  = allAnnual.select('radiation').mean();
// Shaded pixels (low incident radiation) are allocated the sentinel value.
var finalProduct = meanNDMI.where(meanRad.lt(MIN_RADIATION_THRESHOLD), LOW_RAD_VALUE);

// --- Visualization -----------------------------------------------------------
var visualMasked = finalProduct.updateMask(finalProduct.neq(LOW_RAD_VALUE));
Map.addLayer(visualMasked, {min: -0.3, max: 0.3, palette: ['black', 'white', 'green']}, 'Clean Mean NDMI');

// Export the full spatial product (GeoTIFF).
Export.image.toDrive({
  image: finalProduct,
  description: 'NorthernRivers_NDMI_Allocated_Radiation',
  scale: 30,
  region: region,
  fileFormat: 'GeoTIFF'
});

// --- Time-series sampling (5,000 random points) ------------------------------
// Fixed seed ensures the same sample locations on every run.
var samplePoints = ee.FeatureCollection.randomPoints({
  region: region,
  points: 5000,
  seed: 42
});

var sampleTimeSeries = allAnnual.map(function(image) {
  var year = image.get('year');
  return image.reduceRegions({
    collection: samplePoints,
    reducer: ee.Reducer.first(), // Extract pixel value at point location
    scale: 30
  }).map(function(feature) {
    return feature.set('year', year); // Attach the year to every sampled feature
  });
}).flatten();

// Drop points that fall on masked / no-data pixels.
var cleanedSamples = sampleTimeSeries.filter(ee.Filter.notNull(['NDMI']));

Export.table.toDrive({
  collection: cleanedSamples,
  description: 'NorthernRivers_NDMI_TimeSeries_Samples',
  fileFormat: 'CSV',
  selectors: ['year', 'NDMI', 'radiation', '.geo'] // Defines column order in CSV
});

print('--- SCRIPT STATUS ---');
print('1. Spatial Export (GeoTIFF) is ready in the Tasks tab.');
print('2. Time Series Sampling (CSV) is ready in the Tasks tab.');
print('Note: You must click "RUN" in the Tasks tab for both to start exporting.');
