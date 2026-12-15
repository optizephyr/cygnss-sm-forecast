// =========================================================================
// 脚本 1：静态物理属性导出（MERIT DEM + SoilGrids 2.0 + ERA5-Land lai_clim & land_frac）
// 严格对应《实验规范与变量约定_v2.md》
// =========================================================================

var REGION_ID = 'r1_us'; // 可切换: 'r1_us' | 'r2_au' | 'r3_cn'

// GEE GeoTools 后端无法解析简写 'EPSG:6933'，须使用实测通过的等价 OGC WKT（精确对应 EPSG:6933）
var CRS_GRID =
  'PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",' +
  'GEOGCS["WGS 84",DATUM["WGS_1984",' +
  'SPHEROID["WGS 84",6378137,298.257223563]],' +
  'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],' +
  'PROJECTION["Cylindrical_Equal_Area"],' +
  'PARAMETER["standard_parallel_1",30],' +
  'PARAMETER["central_meridian",0],' +
  'PARAMETER["false_easting",0],' +
  'PARAMETER["false_northing",0],' +
  'UNIT["metre",1]]';

var GRID_CELL_M = 36032.220840584;
var GRID_X0_M = -17367530.445161499;
var GRID_Y0_M = 7314540.8306385995;

var REGIONS = {
  r1_us: {canvas_rows: [71, 126],  canvas_cols: [144, 290]}, // 55 x 146
  r2_au: {canvas_rows: [233, 335], canvas_cols: [773, 906]}, // 102 x 133
  r3_cn: {canvas_rows: [71, 149],  canvas_cols: [747, 820]}  // 78 x 73
};

var TRAIN_START = '2018-08-01';
var TRAIN_END_EXCL = '2023-08-01';

function getRegionSpec(regionId) {
  var cfg = REGIONS[regionId];
  var r0 = cfg.canvas_rows[0], r1 = cfg.canvas_rows[1];
  var c0 = cfg.canvas_cols[0], c1 = cfg.canvas_cols[1];

  var xmin = GRID_X0_M + c0 * GRID_CELL_M;
  var xmax = GRID_X0_M + c1 * GRID_CELL_M;
  var ymax = GRID_Y0_M - r0 * GRID_CELL_M;
  var ymin = GRID_Y0_M - r1 * GRID_CELL_M;

  var eps = 10.0;
  var exportRegion = ee.Geometry.Rectangle(
    [xmin + eps, ymin + eps, xmax - eps, ymax - eps],
    ee.Projection(CRS_GRID),
    false
  );

  var crsTransform = [GRID_CELL_M, 0, xmin, 0, -GRID_CELL_M, ymax];
  var proj36km = ee.Projection(CRS_GRID, crsTransform);

  return {
    id: regionId,
    height: r1 - r0,
    width: c1 - c0,
    region: exportRegion,
    crs: CRS_GRID,
    crsTransform: crsTransform,
    proj36km: proj36km
  };
}

var spec = getRegionSpec(REGION_ID);
print('[cygnss_01_static] Region:', spec.id, 'Expected (H x W):', spec.height, 'x', spec.width);

// 1. MERIT DEM -> 先借 mosaic() 解除 90m 固定底层投影绑定，以 1000 m MEAN 金字塔层输入 reduceResolution
//    这样 r1_us 输入瓦片仅 ~6070 x 2027 像元（替代 65430 x 21854），每 36 km 像元内仍有 ~1300-1700 个子像元
var demRaw = ee.Image('MERIT/DEM/v1_0_3').select('dem').toFloat();
var dem1km = ee.ImageCollection([demRaw])
  .mosaic()
  .setDefaultProjection('EPSG:4326', null, 1000);

print('DEM reduceResolution input scale (m):', dem1km.projection().nominalScale());

var demStats = dem1km.reduceResolution({
  reducer: ee.Reducer.mean().combine({
    reducer2: ee.Reducer.stdDev(),
    sharedInputs: true
  }),
  bestEffort: true,
  maxPixels: 4096
}).rename(['elev_mean', 'elev_std']);

// 2. SoilGrids 2.0 (250 m) -> 0-30 cm 厚度加权均值 + 单位换算，同样经 1000 m MEAN 金字塔聚合至 36 km
//    SoilGrids 内置金字塔为精确 MEAN 金字塔，1000 m 恰好为 250 m 的 4x4 均值，面积均值无偏且零超限
function soilDepth0to30(assetId, prefix, divisor) {
  var img = ee.Image(assetId);
  var d0_5   = img.select(prefix + '_0-5cm_mean').toFloat();
  var d5_15  = img.select(prefix + '_5-15cm_mean').toFloat();
  var d15_30 = img.select(prefix + '_15-30cm_mean').toFloat();
  return d0_5.multiply(5.0)
    .add(d5_15.multiply(10.0))
    .add(d15_30.multiply(15.0))
    .divide(30.0 * divisor)
    .rename(prefix);
}

var sandRaw = soilDepth0to30('projects/soilgrids-isric/sand_mean', 'sand', 10.0);
var clayRaw = soilDepth0to30('projects/soilgrids-isric/clay_mean', 'clay', 10.0);
var bdodRaw = soilDepth0to30('projects/soilgrids-isric/bdod_mean', 'bdod', 100.0);
var soilCommonMask = sandRaw.mask().and(clayRaw.mask()).and(bdodRaw.mask());

var soil1km = ee.ImageCollection([
  ee.Image.cat([sandRaw, clayRaw, bdodRaw]).updateMask(soilCommonMask)
]).mosaic().setDefaultProjection('EPSG:4326', null, 1000);

var soil36 = soil1km.reduceResolution({
  reducer: ee.Reducer.mean(),
  bestEffort: true,
  maxPixels: 4096
});

// 3. ERA5-Land: land_frac ([0, 1]) 与 严格训练集 lai_clim (m^2/m^2)
var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
var era5Sample = ee.Image(era5Daily.filterDate(TRAIN_START, '2018-08-05').first());
var era5Proj = era5Sample.select('volumetric_soil_water_layer_1').projection();

var landFrac36 = era5Sample.select('volumetric_soil_water_layer_1')
  .mask()
  .unmask(0)
  .toFloat()
  .setDefaultProjection(era5Proj)
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
  .rename('land_frac');

var laiTrainMean = era5Daily
  .filterDate(TRAIN_START, TRAIN_END_EXCL)
  .map(function(img) {
    return img.select('leaf_area_index_high_vegetation')
      .add(img.select('leaf_area_index_low_vegetation'));
  })
  .mean()
  .setDefaultProjection(era5Proj);

var laiClim36 = laiTrainMean
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
  .rename('lai_clim');

var staticImg = ee.Image.cat([
  demStats,
  soil36,
  laiClim36,
  landFrac36
]).toFloat();

print('Static bands:', staticImg.bandNames());
print('Static region means check:', staticImg.reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: spec.region,
  crs: spec.crs,
  crsTransform: spec.crsTransform,
  maxPixels: 1e7
}));

Map.centerObject(spec.region, 4);
Map.addLayer(demRaw.clip(spec.region), {min: 0, max: 2500}, 'MERIT DEM preview');
Map.addLayer(landFrac36.clip(spec.region), {min: 0, max: 1}, 'land_frac (36km)');

Export.image.toDrive({
  image: staticImg,
  description: 'static_' + spec.id,
  folder: 'cygnss_36km_' + spec.id,
  fileNamePrefix: 'static_' + spec.id,
  region: spec.region,
  crs: spec.crs,
  crsTransform: spec.crsTransform,
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF'
});
