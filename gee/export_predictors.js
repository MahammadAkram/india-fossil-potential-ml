/**************************************************************************************
 * Export predictor layers for India fossil-site prediction  (Code Editor version of NB03)
 *
 * Paste this whole file into https://code.earthengine.google.com (set GEE_PROJECT below)
 * and press Run. It creates 6 export tasks -> open the "Tasks" tab (top right) and press
 * RUN on each one. Files go to Google Drive folder fossil_india_gee.
 *
 * Every layer is aggregated to the project grid: EPSG:4326, 30 arc-sec (~1 km),
 * crsTransform = [1/120, 0, 68, 0, -1/120, 37.5]  ->  3600 cols × 3780 rows,
 * using an area-weighted mean (reduceResolution), so fine data is averaged, not sub-sampled.
 *
 * Exports (one GeoTIFF each):
 *   terrain   SRTM 30 m            elev_mean, elev_std, slope_mean, northness, eastness
 *   hydro     MERIT Hydro 90 m     twi, hand, river_frac
 *   spectral  MODIS MOD09A1 500 m  ndvi, bsi, clay_ratio, iron_ratio, n_clear  (Mar–May 2021–2024)
 *   climate   WorldClim v1         bio01, bio12, bio15
 *   landcover Copernicus LC 100 m  bare, crops, grass, shrub, tree, urban, water_perm, water_seas, snow
 *   access    Oxford/MAP 2015      travel_time  (bias layer only - never a predictor)
 **************************************************************************************/

// ---------------------------------------------------------------- 0. Settings
var GEE_PROJECT = 'your-gee-project-id';     // your Earth Engine Cloud project
var DRIVE_FOLDER = 'fossil_india_gee';

// India outline (buffered 5 km, simplified), built from the official Survey of India boundary
// (DataMeet States/Admin2, 28 states + 8 UTs incl. full J&K and Ladakh).
// Upload gee/india_boundary.zip as a table asset
// (Assets tab -> NEW -> Shape files) named india_boundary, then keep USE_ASSET = true.
// With USE_ASSET = false the exports are clipped to the grid rectangle instead (works, just slower;
// the exact India mask is applied later in NB05 anyway).
var USE_ASSET = true;
var INDIA_ASSET = 'projects/' + GEE_PROJECT + '/assets/india_boundary';

// ---------------------------------------------------------------- 1. Grid and helpers
var CRS = 'EPSG:4326';
var RES = 1 / 120;
var CRS_TRANSFORM = [RES, 0, 68.0, 0, -RES, 37.5];
var GRID_PROJ = ee.Projection(CRS, CRS_TRANSFORM);
var EXPORT_REGION = ee.Geometry.Rectangle([68.0, 6.0, 98.0, 37.5], CRS, false);

var INDIA = USE_ASSET ? ee.FeatureCollection(INDIA_ASSET).geometry() : EXPORT_REGION;

// Aggregate a fine-resolution image onto the 1 km project grid (default: mean)
function toGrid(img, reducer) {
  reducer = reducer || ee.Reducer.mean();
  return img.reduceResolution({reducer: reducer, maxPixels: 65535})
            .reproject({crs: CRS, crsTransform: CRS_TRANSFORM});
}

// ---------------------------------------------------------------- 2. Terrain - SRTM 30 m
var srtm = ee.Image('USGS/SRTMGL1_003').select('elevation');
var slope = ee.Terrain.slope(srtm);                                  // degrees
var aspectRad = ee.Terrain.aspect(srtm).multiply(Math.PI / 180);

var terrain = ee.Image.cat([
  toGrid(srtm).rename('elev_mean'),
  toGrid(srtm, ee.Reducer.stdDev()).rename('elev_std'),             // sub-km roughness
  toGrid(slope).rename('slope_mean'),
  toGrid(aspectRad.cos()).rename('northness'),                       // +1 north-facing
  toGrid(aspectRad.sin()).rename('eastness')                         // +1 east-facing
]).toFloat();

// ---------------------------------------------------------------- 3. Hydrology - MERIT Hydro 90 m
// TWI = ln(a / tan β); a = upstream area (m²) / cell width (~90 m); tan β floored at 0.001
var merit = ee.Image('MERIT/Hydro/v1_0_1');
var mSlope = ee.Terrain.slope(merit.select('elv')).multiply(Math.PI / 180);
var specCatch = merit.select('upa').multiply(1e6).divide(90);
var twi = specCatch.divide(mSlope.tan().max(0.001)).log();

var hydro = ee.Image.cat([
  toGrid(twi).rename('twi'),
  toGrid(merit.select('hnd')).rename('hand'),                        // height above nearest drainage
  toGrid(merit.select('upa').gt(100)).rename('river_frac')           // channels > 100 km² upstream
]).toFloat();

// ---------------------------------------------------------------- 4. Spectral - MODIS MOD09A1, dry-season median
// b01 Red, b02 NIR, b03 Blue, b06 SWIR1, b07 SWIR2; scale 0.0001.
// StateQA: cloud state bits 0–1 = clear, bit 2 = no cloud shadow, bit 10 = no internal cloud.
function maskModis(img) {
  var qa = img.select('StateQA');
  var clear = qa.bitwiseAnd(3).eq(0)
    .and(qa.bitwiseAnd(1 << 2).eq(0))
    .and(qa.bitwiseAnd(1 << 10).eq(0));
  var bands = img.select(
    ['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'sur_refl_b06', 'sur_refl_b07'],
    ['red', 'nir', 'blue', 'swir1', 'swir2']);
  return bands.multiply(0.0001).updateMask(clear)
              .copyProperties(img, ['system:time_start']);
}

var mod = ee.ImageCollection('MODIS/061/MOD09A1')
  .filterBounds(INDIA)
  .filter(ee.Filter.calendarRange(2021, 2024, 'year'))
  .filter(ee.Filter.calendarRange(3, 5, 'month'));                   // Mar–May (pre-monsoon)
var modisProj = mod.first().select('sur_refl_b01').projection();
print('MODIS scenes in collection:', mod.size());

var refl = mod.map(maskModis);
var med = refl.median().setDefaultProjection(modisProj);
var nClear = refl.select('red').count().setDefaultProjection(modisProj);

var red = med.select('red'), nir = med.select('nir'), blue = med.select('blue');
var swir1 = med.select('swir1'), swir2 = med.select('swir2');

var ndvi = nir.subtract(red).divide(nir.add(red));
var bsi = swir1.add(red).subtract(nir.add(blue))
            .divide(swir1.add(red).add(nir.add(blue)));
var clay = swir1.divide(swir2);                                       // clay minerals (shale, mudstone)
var iron = red.divide(blue);                                          // ferric iron (red beds)

var spectral = ee.Image.cat([
  toGrid(ndvi).rename('ndvi'),
  toGrid(bsi).rename('bsi'),
  toGrid(clay).rename('clay_ratio'),
  toGrid(iron).rename('iron_ratio'),
  toGrid(nClear).rename('n_clear')
]).toFloat();

// ---------------------------------------------------------------- 5. Climate - WorldClim v1 (30 arc-sec)
// bio01 = mean annual temp (°C × 10), bio12 = annual precip (mm), bio15 = precip seasonality (CV %)
var climate = ee.Image('WORLDCLIM/V1/BIO')
  .select(['bio01', 'bio12', 'bio15'])
  .reproject({crs: CRS, crsTransform: CRS_TRANSFORM})
  .toFloat();

// ---------------------------------------------------------------- 6. Land cover fractions - Copernicus 100 m (2019)
var lc = ee.Image('COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019');
var landcover = toGrid(lc.select(
  ['bare-coverfraction', 'crops-coverfraction', 'grass-coverfraction',
   'shrub-coverfraction', 'tree-coverfraction', 'urban-coverfraction',
   'water-permanent-coverfraction', 'water-seasonal-coverfraction', 'snow-coverfraction'],
  ['bare', 'crops', 'grass', 'shrub', 'tree', 'urban', 'water_perm', 'water_seas', 'snow']
)).toFloat();

// ---------------------------------------------------------------- 7. Accessibility (bias layer only)
var access = ee.Image('Oxford/MAP/accessibility_to_cities_2015_v1_0')
  .select('accessibility').rename('travel_time')
  .reproject({crs: CRS, crsTransform: CRS_TRANSFORM})
  .toFloat();

// ---------------------------------------------------------------- 8. Quick checks (Console tab)
// Expect: Pinjor slope > Bhuj slope; Bhuj elevation ~100 m; NDVI and BSI between -1 and 1.
var EXPORTS = {
  terrain: terrain, hydro: hydro, spectral: spectral,
  climate: climate, landcover: landcover, access: access
};

var checks = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([76.92, 30.73]), {site: 'Pinjor (Siwalik)'}),
  ee.Feature(ee.Geometry.Point([69.67, 23.25]), {site: 'Bhuj (Kachchh)'})
]);

Object.keys(EXPORTS).forEach(function (name) {
  var vals = EXPORTS[name].sampleRegions({
    collection: checks, properties: ['site'], projection: GRID_PROJ
  });
  print('Check - ' + name, vals);
});

// ---------------------------------------------------------------- 9. Map preview (optional, just for a look)
Map.setCenter(80, 22, 5);
Map.addLayer(INDIA, {color: 'white'}, 'India boundary', false);
Map.addLayer(terrain.select('slope_mean'), {min: 0, max: 30, palette: ['white', 'brown']}, 'slope_mean');
Map.addLayer(spectral.select('bsi'), {min: -0.3, max: 0.3, palette: ['green', 'white', 'orange']}, 'bsi', false);
Map.addLayer(spectral.select('ndvi'), {min: 0, max: 0.8, palette: ['white', 'green']}, 'ndvi', false);

// ---------------------------------------------------------------- 10. Create the 6 export tasks
// Masked pixels are written as -9999. Each export fits in one file (fileDimensions = 4096).
// After pressing Run here, go to the Tasks tab and press RUN on each task.
Object.keys(EXPORTS).forEach(function (name) {
  Export.image.toDrive({
    image: EXPORTS[name].clip(INDIA).unmask(-9999),
    description: 'fpi_' + name + '_1km',
    folder: DRIVE_FOLDER,
    fileNamePrefix: name + '_1km',
    region: EXPORT_REGION,
    crs: CRS,
    crsTransform: CRS_TRANSFORM,
    maxPixels: 1e10,
    fileDimensions: 4096,
    fileFormat: 'GeoTIFF',
    formatOptions: {cloudOptimized: true, noData: -9999}
  });
});

// ---------------------------------------------------------------- 11. OPTIONAL point cross-check
// Upload gee/upload/presences_thinned_5km_gee.csv as a table asset (Assets -> NEW -> CSV file,
// X = lng, Y = lat) named presences_thinned_5km, set POINT_CHECK = true and Run again.
// It exports the GEE values at the fossil sites; NB03 section 11 compares them with the values Python
// reads from the downloaded GeoTIFFs (they must match - this proves the download/grid is correct).
// Feature extraction for modelling is still done in Python (NB06), never from this table.
var POINT_CHECK = false;
var PRESENCE_ASSET = 'projects/' + GEE_PROJECT + '/assets/presences_thinned_5km';
if (POINT_CHECK) {
  var pts = ee.FeatureCollection(PRESENCE_ASSET);
  print('presence points in asset:', pts.size());
  var allBands = ee.Image.cat([terrain, hydro, spectral, climate, landcover]);
  var sampled = allBands.sampleRegions({
    collection: pts, properties: ['pid'], projection: GRID_PROJ, geometries: false
  });
  Export.table.toDrive({
    collection: sampled, description: 'fpi_point_check', folder: DRIVE_FOLDER,
    fileNamePrefix: 'gee_point_check', fileFormat: 'CSV'
  });
}
