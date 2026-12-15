// =========================================================================
// 脚本 1：静态物理属性导出（MERIT DEM + SoilGrids 2.0 + ERA5-Land STATIC & 训练集 lai_clim）
// 严格对应《实验规范与变量约定_v2.md》（v2.1 审阅与 GEE 实测修订版）
//
// 两阶段运行说明（经 GEE 全画布实测验证：90m DEM / 250m SoilGrids 单步聚合至 36km 会触发
// `Reprojection output too large`，必须先导出严格嵌套的中间资产，再二次聚合）：
//   1. 将 STAGE 设为 'step1_export_mid_assets'，运行并提交 2 个 Export.image.toAsset 任务；
//   2. 待 2 个中间 Asset 任务完成后，将 STAGE 设为 'step2_export_static_36km'，运行并提交
//      最终 36 km GeoTIFF 导出任务（显式 Float32 + noData = -9999）。
// =========================================================================

var REGION_ID = 'r1_us'; // 可切换: 'r1_us' | 'r2_au' | 'r3_cn'
var STAGE = 'step1_export_mid_assets'; // 'step1_export_mid_assets' | 'step2_export_static_36km'

// GEE Cloud Asset 根目录（对应当前已登录项目，可按实际项目 ID 调整）
var ASSET_ROOT = 'projects/gen-lang-client-0669490805/assets/cygnss_36km';

var NO_DATA = -9999.0;
var DEM_SHIFT_Z0 = 1000.0; // 高程中心化常数（配合 Float64 彻底消除高原区 E[z^2]-E[z]^2 精度相消）

// GEE GeoTools 后端无法解析简写 'EPSG:6933'，使用实测等价的 OGC WKT（精确对应 EPSG:6933）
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
var MID_NEST_FACTOR = 36; // 严格 36x36 嵌套：每中间像元边长 1000.89502335 m，零跨边界
var MID_CELL_M = GRID_CELL_M / MID_NEST_FACTOR;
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
  var midTransform = [MID_CELL_M, 0, xmin, 0, -MID_CELL_M, ymax];

  return {
    id: regionId,
    height: r1 - r0,
    width: c1 - c0,
    region: exportRegion,
    crs: CRS_GRID,
    crsTransform: crsTransform,
    proj36km: ee.Projection(CRS_GRID, crsTransform),
    midTransform: midTransform,
    projMid: ee.Projection(CRS_GRID, midTransform)
  };
}

var spec = getRegionSpec(REGION_ID);
var demMidAssetId = ASSET_ROOT + '/dem_mid1km_' + spec.id;
var soilMidAssetId = ASSET_ROOT + '/soil_mid1km_' + spec.id;

print('[cygnss_01_static] Region:', spec.id, 'STAGE:', STAGE, 'Expected 36km (H x W):', spec.height, 'x', spec.width);

// =========================================================================
// STAGE 1：原生分辨率 -> 严格嵌套中间等面积网格 (1000.89502335 m, Float64)
//   全部使用 ee.Reducer.mean() 保持精确面积比例权重，避免 reduceResolution(sum) 权重陷阱
// =========================================================================
if (STAGE === 'step1_export_mid_assets') {
  // 1a. MERIT DEM (原生 ~92.77 m) -> [dem_f0, dem_f1, dem_f2]
  //     f0 = 有效陆地覆盖比例；f1 = 面积加权 (z - z0)；f2 = 面积加权 (z - z0)^2
  var demRaw = ee.Image('MERIT/DEM/v1_0_3').select('dem');
  var demProj = demRaw.projection();
  var demM = demRaw.mask().unmask(0).toDouble();
  var demZ = demRaw.toDouble().subtract(DEM_SHIFT_Z0).unmask(0).multiply(demM);
  var demMomentsMid = ee.Image.cat([
    demM.rename('dem_f0'),
    demZ.rename('dem_f1'),
    demZ.multiply(demZ).rename('dem_f2')
  ])
    .setDefaultProjection(demProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 512})
    .toDouble();

  Export.image.toAsset({
    image: demMomentsMid,
    description: 'step1_dem_mid1km_' + spec.id,
    assetId: demMidAssetId,
    region: spec.region,
    crs: spec.crs,
    crsTransform: spec.midTransform,
    maxPixels: 1e10,
    pyramidingPolicy: {'.default': 'mean'}
  });

  // 1b. SoilGrids 2.0 (原生 250 m World_Mollweide) -> 原生公共掩码 + 面积加权 [soil_w, wsand, wclay, wbdod]
  function soilDepth0to30(assetId, prefix, divisor) {
    var img = ee.Image(assetId);
    var d0_5   = img.select(prefix + '_0-5cm_mean').toDouble();
    var d5_15  = img.select(prefix + '_5-15cm_mean').toDouble();
    var d15_30 = img.select(prefix + '_15-30cm_mean').toDouble();
    return d0_5.multiply(5.0)
      .add(d5_15.multiply(10.0))
      .add(d15_30.multiply(15.0))
      .divide(30.0 * divisor)
      .rename(prefix);
  }

  var sandRaw = soilDepth0to30('projects/soilgrids-isric/sand_mean', 'sand', 10.0);
  var clayRaw = soilDepth0to30('projects/soilgrids-isric/clay_mean', 'clay', 10.0);
  var bdodRaw = soilDepth0to30('projects/soilgrids-isric/bdod_mean', 'bdod', 100.0);
  var soilNativeProj = ee.Image('projects/soilgrids-isric/sand_mean').select('sand_0-5cm_mean').projection();

  // 在原生 250 m 网格先取三波段真实公共有效掩码（避免金字塔小数掩码二值化或 .min() 过估交集）
  var soilCommonM = sandRaw.mask().gt(0)
    .and(clayRaw.mask().gt(0))
    .and(bdodRaw.mask().gt(0))
    .unmask(0)
    .toDouble();

  var soilWeightedMid = ee.Image.cat([
    soilCommonM.rename('soil_w'),
    sandRaw.unmask(0).multiply(soilCommonM).rename('soil_wsand'),
    clayRaw.unmask(0).multiply(soilCommonM).rename('soil_wclay'),
    bdodRaw.unmask(0).multiply(soilCommonM).rename('soil_wbdod')
  ])
    .setDefaultProjection(soilNativeProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256})
    .toDouble();

  Export.image.toAsset({
    image: soilWeightedMid,
    description: 'step1_soil_mid1km_' + spec.id,
    assetId: soilMidAssetId,
    region: spec.region,
    crs: spec.crs,
    crsTransform: spec.midTransform,
    maxPixels: 1e10,
    pyramidingPolicy: {'.default': 'mean'}
  });

  print('Step 1 tasks queued. Asset IDs:', demMidAssetId, soilMidAssetId);
}

// =========================================================================
// STAGE 2：严格 36x36 嵌套二次聚合 + ERA5-Land STATIC / 训练集 lai_clim / 冻土代理 -> 36 km GeoTIFF
// =========================================================================
if (STAGE === 'step2_export_static_36km') {
  // 2a. 从中间 Asset 精确重构 36 km elev_mean 与 elev_std（完整保留 90 m 块内方差）
  var demMid = ee.Image(demMidAssetId).setDefaultProjection(spec.projMid);
  var demAgg = demMid
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2048})
    .reproject(spec.proj36km);
  var f0 = demAgg.select('dem_f0');
  var muShift = demAgg.select('dem_f1').divide(f0);
  var ex2Shift = demAgg.select('dem_f2').divide(f0);
  var elevStd = ex2Shift.subtract(muShift.multiply(muShift)).max(0.0).sqrt();
  var demStats = ee.Image.cat([
    muShift.add(DEM_SHIFT_Z0).rename('elev_mean'),
    elevStd.rename('elev_std')
  ]).updateMask(f0.gt(0));

  // 2b. 从中间 Asset 精确重构 36 km sand / clay / bdod（同公共有效面积权重）
  var soilMid = ee.Image(soilMidAssetId).setDefaultProjection(spec.projMid);
  var soilAgg = soilMid
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2048})
    .reproject(spec.proj36km);
  var sw = soilAgg.select('soil_w');
  var soil36 = ee.Image.cat([
    soilAgg.select('soil_wsand').divide(sw).rename('sand'),
    soilAgg.select('soil_wclay').divide(sw).rename('clay'),
    soilAgg.select('soil_wbdod').divide(sw).rename('bdod')
  ]).updateMask(sw.gt(0));

  // 2c. ERA5-Land STATIC（官方陆地覆盖率、湖泊占比、冰川占比）与训练集加权 LAI / 深层土温冻土代理
  var era5Static = ee.Image('ECMWF/ERA5_LAND/STATIC');
  var staticProj = era5Static.select('land_sea_mask').projection();
  var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
  var era5Sample = ee.Image(era5Daily.filterDate(TRAIN_START, '2018-08-05').first());
  var era5Proj = era5Sample.select('volumetric_soil_water_layer_1').projection();

  // 确保海面以 0 参与 36 km 分母，避免沿海陆地覆盖率虚高
  var landFrac36 = era5Static.select('land_sea_mask')
    .unmask(0).toFloat()
    .setDefaultProjection(staticProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('land_frac');

  var lakeCover36 = era5Static.select('lake_cover')
    .unmask(0).toFloat()
    .setDefaultProjection(staticProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('lake_cover');

  var glacierMask36 = era5Static.select('glacier_mask')
    .unmask(0).toFloat()
    .setDefaultProjection(staticProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('glacier_mask');

  var era5ValidFrac36 = era5Sample.select('volumetric_soil_water_layer_1')
    .mask().unmask(0).toFloat()
    .setDefaultProjection(era5Proj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('era5_valid_frac');

  // 高低植被覆盖度加权叶面积指数：LAI_weighted = cvh * lai_hv + cvl * lai_lv（原生网格相乘后聚合）
  var cvh = era5Static.select('high_vegetation_cover').unmask(0).toFloat();
  var cvl = era5Static.select('low_vegetation_cover').unmask(0).toFloat();
  var laiTrainMean = era5Daily
    .filterDate(TRAIN_START, TRAIN_END_EXCL)
    .map(function(img) {
      return img.select('leaf_area_index_high_vegetation').multiply(cvh)
        .add(img.select('leaf_area_index_low_vegetation').multiply(cvl));
    })
    .mean()
    .setDefaultProjection(era5Proj);

  var laiClim36 = laiTrainMean
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('lai_clim');

  // 深层土壤温度(100-289 cm)训练期 5 年最大值（K）：< 273.15 K 可辅助识别多年冻土区（r3_cn 西缘）
  var st4TrainMax36 = era5Daily
    .filterDate(TRAIN_START, TRAIN_END_EXCL)
    .select('soil_temperature_level_4')
    .max()
    .setDefaultProjection(era5Proj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .rename('st4_train_max');

  var staticImg = ee.Image.cat([
    demStats,
    soil36,
    laiClim36,
    landFrac36,
    lakeCover36,
    glacierMask36,
    era5ValidFrac36,
    st4TrainMax36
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
  Map.addLayer(staticImg.select('elev_std').clip(spec.region), {min: 0, max: 600}, 'elev_std (36km)');
  Map.addLayer(staticImg.select('land_frac').clip(spec.region), {min: 0, max: 1}, 'land_frac (36km)');

  Export.image.toDrive({
    image: staticImg.unmask({value: NO_DATA, sameFootprint: false}).toFloat(),
    description: 'static_' + spec.id,
    folder: 'cygnss_36km_' + spec.id,
    fileNamePrefix: 'static_' + spec.id,
    region: spec.region,
    crs: spec.crs,
    crsTransform: spec.crsTransform,
    maxPixels: 1e10,
    fileFormat: 'GeoTIFF',
    formatOptions: {noData: NO_DATA}
  });
}
