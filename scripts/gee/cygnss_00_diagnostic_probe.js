// =========================================================================
// 脚本 0：GEE 实测诊断探针（验证两轮审核遗留的全部实证问题，零导出任务）
// 在 GEE Code Editor 中运行即可在 Console 输出全部实测数据：
//   [1] SoilGrids 2.0 真实投影、原生掩码差异、原生 250m vs 旧 1km vs 严格嵌套聚合误差
//   [2] MERIT DEM 原生 90m 真值 vs 旧 1km vs 严格嵌套双精度二阶矩聚合误差 + 全区内存核查
//   [3] ECMWF/ERA5_LAND/STATIC 波段、海面掩码、land_frac/lai_clim 对比、冰川与深层土温冻土核查
//   [4] ERA5-Land 2923 天完整性、8 年极值(>0.70 有机土)、气象双线性(当前 vs 原生 vs 面积均值)对照
//   [5] SMAP L4 (GEE SPL4SMGP/008) 投影、2923 天 8 时次完整性、时间戳、8 年极值(>0.70)与双层掩码核查
// =========================================================================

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
  r1_us: {canvas_rows: [71, 126],  canvas_cols: [144, 290]},
  r2_au: {canvas_rows: [233, 335], canvas_cols: [773, 906]},
  r3_cn: {canvas_rows: [71, 149],  canvas_cols: [747, 820]}
};

function getRegionSpec(regionId) {
  var cfg = REGIONS[regionId];
  var r0 = cfg.canvas_rows[0], r1 = cfg.canvas_rows[1];
  var c0 = cfg.canvas_cols[0], c1 = cfg.canvas_cols[1];
  var xmin = GRID_X0_M + c0 * GRID_CELL_M;
  var xmax = GRID_X0_M + c1 * GRID_CELL_M;
  var ymax = GRID_Y0_M - r0 * GRID_CELL_M;
  var ymin = GRID_Y0_M - r1 * GRID_CELL_M;
  var eps = 10.0;
  var region = ee.Geometry.Rectangle([xmin + eps, ymin + eps, xmax - eps, ymax - eps], ee.Projection(CRS_GRID), false);
  var gt36 = [GRID_CELL_M, 0, xmin, 0, -GRID_CELL_M, ymax];
  var midCell = GRID_CELL_M / 36.0;
  var gtMid = [midCell, 0, xmin, 0, -midCell, ymax];
  return {
    id: regionId,
    region: region,
    gt36: gt36,
    proj36: ee.Projection(CRS_GRID, gt36),
    gtMid: gtMid,
    projMid: ee.Projection(CRS_GRID, gtMid)
  };
}

function cellRect(r, c) {
  var xmin = GRID_X0_M + c * GRID_CELL_M;
  var xmax = xmin + GRID_CELL_M;
  var ymax = GRID_Y0_M - r * GRID_CELL_M;
  var ymin = ymax - GRID_CELL_M;
  return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(CRS_GRID), false);
}

var specUS = getRegionSpec('r1_us');
var specAU = getRegionSpec('r2_au');
var specCN = getRegionSpec('r3_cn');

// =========================================================================
// [1] SoilGrids 2.0 实测探针
// =========================================================================
var sandImg = ee.Image('projects/soilgrids-isric/sand_mean');
var clayImg = ee.Image('projects/soilgrids-isric/clay_mean');
var bdodImg = ee.Image('projects/soilgrids-isric/bdod_mean');
var soilNativeProj = sandImg.select('sand_0-5cm_mean').projection();

print('=== [1] SoilGrids Native Projection ===', soilNativeProj);
print('[1] SoilGrids nominalScale (m):', soilNativeProj.nominalScale());

function soilDepth0to30(img, prefix, divisor) {
  return img.select(prefix + '_0-5cm_mean').toDouble().multiply(5.0)
    .add(img.select(prefix + '_5-15cm_mean').toDouble().multiply(10.0))
    .add(img.select(prefix + '_15-30cm_mean').toDouble().multiply(15.0))
    .divide(30.0 * divisor)
    .rename(prefix);
}

var sandRaw = soilDepth0to30(sandImg, 'sand', 10.0);
var clayRaw = soilDepth0to30(clayImg, 'clay', 10.0);
var bdodRaw = soilDepth0to30(bdodImg, 'bdod', 100.0);

var soilPatch = ee.Geometry.Rectangle([
  GRID_X0_M + 215 * GRID_CELL_M, GRID_Y0_M - 110 * GRID_CELL_M,
  GRID_X0_M + 225 * GRID_CELL_M, GRID_Y0_M - 104 * GRID_CELL_M
], ee.Projection(CRS_GRID), false);

var mS = sandRaw.mask().unmask(0), mC = clayRaw.mask().unmask(0), mB = bdodRaw.mask().unmask(0);
print('[1] SoilGrids native 250m mask disagree frac (Gulf patch):',
  mS.neq(mC).or(mS.neq(mB)).reduceRegion({
    reducer: ee.Reducer.mean(), geometry: soilPatch, crs: soilNativeProj, maxPixels: 1e8
  }));

var soilCommonNative = mS.gt(0).and(mC.gt(0)).and(mB.gt(0)).unmask(0).toDouble();
var soilWeighted = ee.Image.cat([
  soilCommonNative.rename('w'),
  sandRaw.unmask(0).multiply(soilCommonNative).rename('wsand'),
  clayRaw.unmask(0).multiply(soilCommonNative).rename('wclay'),
  bdodRaw.unmask(0).multiply(soilCommonNative).rename('wbdod')
]).setDefaultProjection(soilNativeProj);

var soilMid = soilWeighted.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256}).reproject(specUS.projMid);
var soilNewAgg = soilMid.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2048}).reproject(specUS.proj36);
var soilW36 = soilNewAgg.select('w');
var soilNew = ee.Image.cat([
  soilNewAgg.select('wsand').divide(soilW36).rename('sand'),
  soilNewAgg.select('wclay').divide(soilW36).rename('clay'),
  soilNewAgg.select('wbdod').divide(soilW36).rename('bdod')
]).updateMask(soilW36.gt(0));

var soilOldCommon = sandRaw.mask().and(clayRaw.mask()).and(bdodRaw.mask());
var soilOld = ee.ImageCollection([
  ee.Image.cat([sandRaw, clayRaw, bdodRaw]).updateMask(soilOldCommon)
]).mosaic().setDefaultProjection('EPSG:4326', null, 1000)
  .reduceResolution({reducer: ee.Reducer.mean(), bestEffort: true, maxPixels: 4096})
  .reproject(specUS.proj36);

var gSoilInland = cellRect(88, 250);
var gSoilCoast  = cellRect(106, 220);
print('[1] SoilGrids inland cell GT (250m):', ee.Image.cat([sandRaw, clayRaw, bdodRaw]).updateMask(soilCommonNative).reduceRegion({reducer: ee.Reducer.mean(), geometry: gSoilInland, crs: soilNativeProj, maxPixels: 1e7}));
print('[1] SoilGrids inland cell Old (1km 4326):', soilOld.reduceRegion({reducer: ee.Reducer.first(), geometry: gSoilInland.centroid(1), crs: specUS.proj36}));
print('[1] SoilGrids inland cell New (nested mid):', soilNew.reduceRegion({reducer: ee.Reducer.first(), geometry: gSoilInland.centroid(1), crs: specUS.proj36}));
print('[1] SoilGrids coastal cell GT (250m):', ee.Image.cat([sandRaw, clayRaw, bdodRaw]).updateMask(soilCommonNative).reduceRegion({reducer: ee.Reducer.mean(), geometry: gSoilCoast, crs: soilNativeProj, maxPixels: 1e7}));
print('[1] SoilGrids coastal cell Old (1km 4326):', soilOld.reduceRegion({reducer: ee.Reducer.first(), geometry: gSoilCoast.centroid(1), crs: specUS.proj36}));
print('[1] SoilGrids coastal cell New (nested mid):', soilNew.reduceRegion({reducer: ee.Reducer.first(), geometry: gSoilCoast.centroid(1), crs: specUS.proj36}));
print('[1] SoilGrids Gulf 60-cell |Old - New| (mean & max):',
  soilOld.subtract(soilNew).abs().reduceRegion({
    reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.max(), sharedInputs: true}),
    geometry: soilPatch, crs: specUS.proj36, maxPixels: 1e6
  }));

// =========================================================================
// [2] MERIT DEM 实测探针（90m 真值 vs 旧 1km vs 严格嵌套双精度二阶矩）
// =========================================================================
var demRaw = ee.Image('MERIT/DEM/v1_0_3').select('dem');
var demProj = demRaw.projection();
print('=== [2] MERIT DEM Projection ===', demProj, 'scale(m):', demProj.nominalScale());

var Z0 = 1000.0;
var demM = demRaw.mask().unmask(0).toDouble();
var demZ = demRaw.toDouble().subtract(Z0).unmask(0).multiply(demM);
var demMoments = ee.Image.cat([
  demM.rename('f0'),
  demZ.rename('f1'),
  demZ.multiply(demZ).rename('f2')
]).setDefaultProjection(demProj);

function buildDemNew(spec) {
  var mid = demMoments.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 512}).reproject(spec.projMid);
  var agg = mid.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2048}).reproject(spec.proj36);
  var f0 = agg.select('f0');
  var muS = agg.select('f1').divide(f0);
  var ex2 = agg.select('f2').divide(f0);
  var sd = ex2.subtract(muS.multiply(muS)).max(0.0).sqrt();
  return ee.Image.cat([muS.add(Z0).rename('elev_mean'), sd.rename('elev_std')]).updateMask(f0.gt(0));
}

function buildDemOld(spec) {
  return ee.ImageCollection([demRaw.toFloat()]).mosaic()
    .setDefaultProjection('EPSG:4326', null, 1000)
    .reduceResolution({
      reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.stdDev(), sharedInputs: true}),
      bestEffort: true, maxPixels: 4096
    }).rename(['elev_mean', 'elev_std']).reproject(spec.proj36);
}

var demNewUS = buildDemNew(specUS), demOldUS = buildDemOld(specUS);
var demNewCN = buildDemNew(specCN), demOldCN = buildDemOld(specCN);

var demCells = [
  {name: 'us_plain',    spec: specUS, dOld: demOldUS, dNew: demNewUS, r: 84,  c: 210},
  {name: 'us_rockies',  spec: specUS, dOld: demOldUS, dNew: demNewUS, r: 85,  c: 185},
  {name: 'us_coastal',  spec: specUS, dOld: demOldUS, dNew: demNewUS, r: 107, c: 217},
  {name: 'cn_sichuan',  spec: specCN, dOld: demOldCN, dNew: demNewCN, r: 98,  c: 756}
];
demCells.forEach(function(item) {
  var g = cellRect(item.r, item.c);
  var gt = demRaw.toDouble().reduceRegion({
    reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.stdDev(), sharedInputs: true}),
    geometry: g, crs: demProj, maxPixels: 1e7
  });
  var vOld = item.dOld.reduceRegion({reducer: ee.Reducer.first(), geometry: g.centroid(1), crs: item.spec.proj36});
  var vNew = item.dNew.reduceRegion({reducer: ee.Reducer.first(), geometry: g.centroid(1), crs: item.spec.proj36});
  print('[2] DEM ' + item.name + ' (GT_90m / Old_1km / New_2stage):', ee.Dictionary({gt_90m: gt, old_1km: vOld, new_2stage: vNew}));
});

// =========================================================================
// [3] ERA5-Land STATIC + land_frac + lai_clim + 冻土核查
// =========================================================================
var era5Static = ee.Image('ECMWF/ERA5_LAND/STATIC');
print('=== [3] ERA5-Land STATIC bands ===', era5Static.bandNames());
var lsmBand = era5Static.select('land_sea_mask');
var staticProj = lsmBand.projection();
var oceanPt = ee.Geometry.Point([-90.0, 25.0]);
print('[3] STATIC ocean point values:', era5Static.select(['land_sea_mask', 'lake_cover', 'glacier_mask', 'high_vegetation_cover', 'low_vegetation_cover']).reduceRegion({reducer: ee.Reducer.first(), geometry: oceanPt, crs: staticProj}));
print('[3] STATIC ocean point lsm mask:', lsmBand.mask().reduceRegion({reducer: ee.Reducer.first(), geometry: oceanPt, crs: staticProj}));

var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
var era5Sample = ee.Image(era5Daily.filterDate('2018-08-01', '2018-08-05').first());
var era5Proj = era5Sample.select('volumetric_soil_water_layer_1').projection();
var cvh = era5Static.select('high_vegetation_cover').unmask(0);
var cvl = era5Static.select('low_vegetation_cover').unmask(0);

var lai2020 = era5Daily.filterDate('2020-01-01', '2021-01-01');
var laiOldNat = lai2020.map(function(i) { return i.select('leaf_area_index_high_vegetation').add(i.select('leaf_area_index_low_vegetation')); }).mean().setDefaultProjection(era5Proj);
var laiNewNat = lai2020.map(function(i) { return i.select('leaf_area_index_high_vegetation').multiply(cvh).add(i.select('leaf_area_index_low_vegetation').multiply(cvl)); }).mean().setDefaultProjection(era5Proj);
var st4Mean = era5Daily.filterDate('2018-08-01', '2023-08-01').select('soil_temperature_level_4').mean().setDefaultProjection(era5Proj);
var st4Max  = era5Daily.filterDate('2018-08-01', '2023-08-01').select('soil_temperature_level_4').max().setDefaultProjection(era5Proj);

[specUS, specAU, specCN].forEach(function(sp) {
  var lfOld = era5Sample.select('volumetric_soil_water_layer_1').mask().unmask(0).toFloat().setDefaultProjection(era5Proj).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var lfNew = lsmBand.unmask(0).toFloat().setDefaultProjection(staticProj).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var lake36 = era5Static.select('lake_cover').unmask(0).toFloat().setDefaultProjection(staticProj).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var glac36 = era5Static.select('glacier_mask').unmask(0).toFloat().setDefaultProjection(staticProj).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var st4Mean36 = st4Mean.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var st4Max36  = st4Max.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);

  var counts = ee.Image.cat([
    lfOld.gte(0.5).rename('n_lfOld_ge05'),
    lfNew.gte(0.5).rename('n_lfNew_ge05'),
    lfOld.gte(0.5).neq(lfNew.gte(0.5)).rename('n_lf_disagree'),
    lake36.gt(0.5).rename('n_lake_gt05'),
    glac36.gt(0.01).rename('n_glacier_gt001'),
    st4Mean36.lt(273.15).rename('n_st4Mean_lt0C'),
    st4Max36.lt(273.15).rename('n_st4Max_lt0C')
  ]).reduceRegion({reducer: ee.Reducer.sum(), geometry: sp.region, crs: sp.proj36, maxPixels: 1e6});

  var laiOld36 = laiOldNat.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var laiNew36 = laiNewNat.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(sp.proj36);
  var laiStats = ee.Image.cat([laiOld36.rename('lai_old'), laiNew36.rename('lai_new')]).updateMask(lfNew.gte(0.5))
    .reduceRegion({reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.max(), sharedInputs: true}), geometry: sp.region, crs: sp.proj36, maxPixels: 1e6});

  print('[3] Region ' + sp.id + ' land/glacier/st4/LAI:', ee.Dictionary({counts: counts, lai: laiStats}));
});

// =========================================================================
// [4] ERA5-Land 日完整性、8 年极值(>0.70 有机土)、气象双线性 vs 面积平均对照
// =========================================================================
var era5All = era5Daily.filterDate('2018-08-01', '2026-08-02');
print('=== [4] ERA5-Land 2018-08-01..2026-08-01 count (expected 2923) ===', era5All.size());
print('[4] ERA5-Land latest available date:', ee.Date(era5Daily.sort('system:time_start', false).first().get('system:time_start')).format('yyyy-MM-dd'));

var era5Ext = era5All.map(function(img) {
  var s1 = img.select('volumetric_soil_water_layer_1').rename('s1');
  var s2 = img.select('volumetric_soil_water_layer_2').rename('s2');
  var s3 = img.select('volumetric_soil_water_layer_3');
  var root = s1.multiply(0.07).add(s2.multiply(0.21)).add(s3.multiply(0.72)).rename('root');
  var tp = img.select('total_precipitation_sum').multiply(1000.0).rename('tp_mm');
  var ssrd = img.select('surface_solar_radiation_downwards_sum').divide(86400.0).rename('ssrd_wm2');
  return ee.Image.cat([s1, s2, root, tp, img.select(['temperature_2m', 'dewpoint_temperature_2m']), ssrd]);
});
var era5Max = era5Ext.max().setDefaultProjection(era5Proj);
var era5Min = era5Ext.min().setDefaultProjection(era5Proj);

[specUS, specAU, specCN].forEach(function(sp) {
  var rMax = era5Max.reduceRegion({reducer: ee.Reducer.max(), geometry: sp.region, crs: era5Proj, maxPixels: 1e7});
  var rMin = era5Min.reduceRegion({reducer: ee.Reducer.min(), geometry: sp.region, crs: era5Proj, maxPixels: 1e7});
  var gt07 = ee.Image.cat([
    era5Max.select('s1').gt(0.70).rename('s1_px_gt07'),
    era5Max.select('s2').gt(0.70).rename('s2_px_gt07'),
    era5Max.select('root').gt(0.70).rename('root_px_gt07')
  ]).reduceRegion({reducer: ee.Reducer.sum(), geometry: sp.region, crs: era5Proj, maxPixels: 1e7});
  print('[4] ERA5 8yr native bounds ' + sp.id + ':', ee.Dictionary({min: rMin, max: rMax, px_gt070: gt07}));
});

// 2023-07 气象双线性(当前 vs 先reproject原生) vs 面积平均对照 (r1_us)
var julyCol = era5Daily.filterDate('2023-07-01', '2023-08-01');
var julyFirst = ee.Image(julyCol.first());
var lm0 = julyFirst.select('volumetric_soil_water_layer_1').mask();
var atmRaw0 = ee.Image.cat([
  julyFirst.select('temperature_2m').rename('t2m'),
  julyFirst.select('dewpoint_temperature_2m').rename('d2m'),
  julyFirst.select('surface_solar_radiation_downwards_sum').divide(86400.0).max(0.0).rename('ssrd')
]).updateMask(lm0).setDefaultProjection(era5Proj);

var bilinCur0 = atmRaw0.resample('bilinear').reproject(specUS.proj36);
var bilinNat0 = atmRaw0.reproject(era5Proj).resample('bilinear').reproject(specUS.proj36);
var area0 = atmRaw0.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(specUS.proj36);
var lfUS = lsmBand.unmask(0).toFloat().setDefaultProjection(staticProj).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(specUS.proj36);

print('[4] Met 2023-07-01 |bilinCur - bilinNative| (tests if 22km pyramid used!):',
  bilinCur0.subtract(bilinNat0).abs().reduceRegion({
    reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.max(), sharedInputs: true}),
    geometry: specUS.region, crs: specUS.proj36, maxPixels: 1e6
  }));

print('[4] Met 2023-07-01 coastal fallback count on land_frac>=0.5 (r1_us):',
  bilinCur0.select('t2m').mask().eq(0).and(area0.select('t2m').mask().gt(0)).updateMask(lfUS.gte(0.5))
    .reduceRegion({reducer: ee.Reducer.sum().combine({reducer2: ee.Reducer.count(), sharedInputs: true}), geometry: specUS.region, crs: specUS.proj36, maxPixels: 1e6}));

var julyDiffMean = julyCol.map(function(img) {
  var lm = img.select('volumetric_soil_water_layer_1').mask();
  var raw = ee.Image.cat([
    img.select('temperature_2m').rename('t2m'),
    img.select('dewpoint_temperature_2m').rename('d2m'),
    img.select('surface_solar_radiation_downwards_sum').divide(86400.0).max(0.0).rename('ssrd')
  ]).updateMask(lm).setDefaultProjection(era5Proj);
  var ar = raw.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(specUS.proj36);
  var bi = raw.resample('bilinear').reproject(specUS.proj36).unmask(ar);
  var d = bi.subtract(ar).updateMask(lfUS.gte(0.5));
  return ee.Image.cat([d.abs().rename(['t2m_ae', 'd2m_ae', 'ssrd_ae']), d.pow(2).rename(['t2m_se', 'd2m_se', 'ssrd_se'])]);
}).mean().reduceRegion({reducer: ee.Reducer.mean(), geometry: specUS.region, crs: specUS.proj36, maxPixels: 1e6});
print('[4] Met July-2023 bilin(fallback) vs areaMean (MAE & MSE, r1_us):', julyDiffMean);

// =========================================================================
// [5] SMAP L4 (GEE SPL4SMGP/008) 投影、8 时次完整性、8 年极值(>0.70)核查
// =========================================================================
var smapCol = ee.ImageCollection('NASA/SMAP/SPL4SMGP/008').select(['sm_surface', 'sm_rootzone']);
var smapFirst = ee.Image(smapCol.filterDate('2018-08-01', '2018-08-05').first());
var smapProj = smapFirst.select('sm_surface').projection();
print('=== [5] SMAP L4 GEE Projection ===', smapProj, 'scale(m):', smapProj.nominalScale());
print('[5] SMAP L4 latest ts:', ee.Date(smapCol.sort('system:time_start', false).first().get('system:time_start')).format('yyyy-MM-dd HH:mm'));
print('[5] SMAP L4 2023-07-15 timestamps:', smapCol.filterDate('2023-07-15', '2023-07-16').aggregate_array('system:time_start').map(function(t) { return ee.Date(t).format('yyyy-MM-dd HH:mm:ss'); }));

var smapAll = smapCol.filterDate('2018-08-01', '2026-08-02');
print('[5] SMAP L4 total images in 2923d (expected 23384):', smapAll.size());

// 统计每日时次数 != 8 的日期（按年汇总防超时）
var YEAR_CHUNKS = [
  {tag: 'y1', start: '2018-08-01', end: '2019-08-01'},
  {tag: 'y2', start: '2019-08-01', end: '2020-08-01'},
  {tag: 'y3', start: '2020-08-01', end: '2021-08-01'},
  {tag: 'y4', start: '2021-08-01', end: '2022-08-01'},
  {tag: 'y5', start: '2022-08-01', end: '2023-08-01'},
  {tag: 'y6', start: '2023-08-01', end: '2024-08-01'},
  {tag: 'y7', start: '2024-08-01', end: '2025-08-01'},
  {tag: 'y8', start: '2025-08-01', end: '2026-08-02'}
];
YEAR_CHUNKS.forEach(function(ch) {
  var sD = ee.Date(ch.start), eD = ee.Date(ch.end);
  var nD = eD.difference(sD, 'day').round();
  var sub = smapCol.filterDate(sD, eD);
  var badDays = ee.List.sequence(0, nD.subtract(1)).map(function(o) {
    var d = sD.advance(ee.Number(o), 'day');
    var dc = sub.filterDate(d, d.advance(1, 'day'));
    var n = dc.size();
    var nUniq = dc.aggregate_array('system:time_start').distinct().size();
    return ee.Algorithms.If(n.eq(8).and(nUniq.eq(8)), null, d.format('yyyy-MM-dd').cat(':n=').cat(n.format('%d')).cat(',u=').cat(nUniq.format('%d')));
  }).removeAll([null]);
  print('[5] SMAP L4 non-8-step days ' + ch.tag + ' (count & sample):', badDays.size(), badDays.slice(0, 10));
});

var smapMax = smapAll.max().setDefaultProjection(smapProj);
var smapMin = smapAll.min().setDefaultProjection(smapProj);
[specUS, specAU, specCN].forEach(function(sp) {
  var rMax = smapMax.reduceRegion({reducer: ee.Reducer.max(), geometry: sp.region, crs: smapProj, maxPixels: 1e7});
  var rMin = smapMin.reduceRegion({reducer: ee.Reducer.min(), geometry: sp.region, crs: smapProj, maxPixels: 1e7});
  var gt07 = ee.Image.cat([
    smapMax.select('sm_surface').gt(0.70).rename('surf_px_gt07'),
    smapMax.select('sm_rootzone').gt(0.70).rename('root_px_gt07')
  ]).reduceRegion({reducer: ee.Reducer.sum(), geometry: sp.region, crs: smapProj, maxPixels: 1e7});
  print('[5] SMAP L4 8yr bounds ' + sp.id + ':', ee.Dictionary({min: rMin, max: rMax, px_gt070: gt07}));
});

// =========================================================================
// [6] 全区画布单阶段内存可行性实测（判断 DEM/SoilGrids 严格嵌套两阶段是否必须先导 Asset）
// =========================================================================
print('[6] DEM 2-stage full r1_us canvas check:',
  demNewUS.reduceRegion({reducer: ee.Reducer.mean(), geometry: specUS.region, crs: specUS.proj36, maxPixels: 1e7}));
print('[6] SoilGrids 2-stage full r1_us canvas check:',
  soilNew.reduceRegion({reducer: ee.Reducer.mean(), geometry: specUS.region, crs: specUS.proj36, maxPixels: 1e7}));

