// =========================================================================
// 脚本 4A：NOAA/GFS0P25 第 0 批只读诊断探针（零导出任务，GEE Console 直接运行）
// 严格对应《实验设计_v2_36km.md》与《实验规范与变量约定_v2.md》（v2.3 最终冻结版）
//
// 核验项目：
//   [1] 元数据与波段契约：验证 creation_time == system:time_start、原生投影 (0.25°) 与 4 关键波段存在性
//   [2] 2018-08-01..2026-08-01 全 8 年 12:00 UTC 完整率统计：
//       逐年核查 f018..f252 共 40 个 6h 步长（覆盖 10 个完整 UTC 日）及关键边界 f018/f132/f252 完整率，
//       并输出缺测起报日列表，用于确定入库门禁参数
//   [3] 物理量纲与露点反算交叉校验（vs ERA5-Land DAILY_AGGR，r1_us Lead 1）：
//       核验 t2m(°C->K)、Magnus 公式反算 d2m(K) 且 d2m <= t2m、tp 4 步累计 (mm/day)、
//       ssrd 4 步均值 (W/m²) 与同期 ERA5-Land 的偏差、MAE 与极值
//   [4] 三区 (r1_us / r2_au / r3_cn) 36 km EASE-Grid 2.0 画布零缺失核验（含 Lead 10 末边界 f234..f252）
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
  r1_us: {canvas_rows: [71, 126],  canvas_cols: [144, 290]}, // 55 x 146 = 8,030 px
  r2_au: {canvas_rows: [233, 335], canvas_cols: [773, 906]}, // 102 x 133 = 13,566 px
  r3_cn: {canvas_rows: [71, 149],  canvas_cols: [747, 820]}  // 78 x 73 = 5,694 px
};

var YEAR_CHUNKS = [
  {tag: 'y1_2018_2019', start: '2018-08-01', end: '2019-08-01'},
  {tag: 'y2_2019_2020', start: '2019-08-01', end: '2020-08-01'},
  {tag: 'y3_2020_2021', start: '2020-08-01', end: '2021-08-01'},
  {tag: 'y4_2021_2022', start: '2021-08-01', end: '2022-08-01'},
  {tag: 'y5_2022_2023', start: '2022-08-01', end: '2023-08-01'},
  {tag: 'y6_2023_2024', start: '2023-08-01', end: '2024-08-01'},
  {tag: 'y7_2024_2025', start: '2024-08-01', end: '2025-08-01'},
  {tag: 'y8_2025_2026', start: '2025-08-01', end: '2026-08-02'}
];

// 12:00 UTC 起报覆盖 [t0+1 .. t0+10] 全部 10 个完整 UTC 日所需的 40 个 6h 步长 (f18, f24, ..., f252)
var REQUIRED_40_STEPS = [];
for (var h = 18; h <= 252; h += 6) {
  REQUIRED_40_STEPS.push(h);
}
var REQUIRED_40_LIST = ee.List(REQUIRED_40_STEPS);

var GFS_RAW_BANDS = [
  'temperature_2m_above_ground',
  'relative_humidity_2m_above_ground',
  'total_precipitation_surface',
  'downward_shortwave_radiation_flux'
];

function getRegionSpec(regionId) {
  var cfg = REGIONS[regionId];
  var r0 = cfg.canvas_rows[0], r1 = cfg.canvas_rows[1];
  var c0 = cfg.canvas_cols[0], c1 = cfg.canvas_cols[1];
  var xmin = GRID_X0_M + c0 * GRID_CELL_M;
  var xmax = GRID_X0_M + c1 * GRID_CELL_M;
  var ymax = GRID_Y0_M - r0 * GRID_CELL_M;
  var ymin = GRID_Y0_M - r1 * GRID_CELL_M;
  var eps = 10.0;
  var region = ee.Geometry.Rectangle(
    [xmin + eps, ymin + eps, xmax - eps, ymax - eps],
    ee.Projection(CRS_GRID),
    false
  );
  var crsTransform = [GRID_CELL_M, 0, xmin, 0, -GRID_CELL_M, ymax];
  return {
    id: regionId,
    height: r1 - r0,
    width: c1 - c0,
    nPixels: (r1 - r0) * (c1 - c0),
    region: region,
    crsTransform: crsTransform,
    proj36km: ee.Projection(CRS_GRID, crsTransform)
  };
}

var gfsCol = ee.ImageCollection('NOAA/GFS0P25');
var era5Col = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');

// =========================================================================
// [1] 元数据、原生投影与波段契约核验
// =========================================================================
var sampleImg = ee.Image(
  gfsCol
    .filterDate('2021-07-15', '2021-07-16')
    .filter(ee.Filter.eq('creation_time', ee.Date('2021-07-15T12:00:00Z').millis()))
    .filter(ee.Filter.eq('forecast_hours', 24))
    .first()
);
var gfsProj = sampleImg.select('temperature_2m_above_ground').projection();

print('=== [1] NOAA/GFS0P25 Metadata & Band Contract ===');
print('[1] Latest available creation_time:',
  ee.Date(gfsCol.sort('creation_time', false).first().get('creation_time')).format('yyyy-MM-dd HH:mm'));
print('[1] Sample 2021-07-15 12Z f024 bandNames:', sampleImg.bandNames());
print('[1] Sample system:time_start == creation_time:',
  ee.Number(sampleImg.get('system:time_start')).eq(ee.Number(sampleImg.get('creation_time'))));
print('[1] Sample forecast_time (expect 2021-07-16 12:00):',
  ee.Date(sampleImg.get('forecast_time')).format('yyyy-MM-dd HH:mm'));
print('[1] Native projection & nominalScale (m):', gfsProj, gfsProj.nominalScale());

// 跨年份抽检 4 关键波段存在性（含 f018 / f132 / f252）
var probeDates = ['2018-08-15', '2021-07-15', '2024-04-15', '2026-07-15'];
probeDates.forEach(function(dStr) {
  var initMs = ee.Date(dStr + 'T12:00:00Z').millis();
  var sub = gfsCol
    .filterDate(dStr, ee.Date(dStr).advance(1, 'day'))
    .filter(ee.Filter.eq('creation_time', initMs))
    .filter(ee.Filter.inList('forecast_hours', [18, 132, 252]));
  var bandCounts = sub.map(function(im) {
    var hasAll4 = ee.List(GFS_RAW_BANDS).map(function(b) {
      return im.bandNames().contains(b);
    }).reduce(ee.Reducer.min());
    return ee.Feature(null, {
      fh: im.get('forecast_hours'),
      hasAll4: hasAll4,
      nBands: im.bandNames().size()
    });
  });
  print('[1] Band availability ' + dStr + ' 12Z (f18/f132/f252):', bandCounts);
});

// =========================================================================
// [2] 全 8 年 (2018-08-01..2026-08-01) 12:00 UTC 完整率审计
// =========================================================================
print('=== [2] 8-Year 12:00 UTC Completeness Audit (f018..f252, 40 steps/day) ===');

YEAR_CHUNKS.forEach(function(c) {
  var startDate = ee.Date(c.start);
  var endDate = ee.Date(c.end);
  var nDays = endDate.difference(startDate, 'day').round();

  var yrCol = gfsCol
    .filterDate(startDate, endDate)
    .filter(ee.Filter.inList('forecast_hours', REQUIRED_40_LIST));

  var dayStats = ee.FeatureCollection(
    ee.List.sequence(0, nDays.subtract(1)).map(function(offset) {
      var d = startDate.advance(ee.Number(offset), 'day');
      var initMs = d.advance(12, 'hour').millis();
      var dayCol = yrCol.filter(ee.Filter.eq('creation_time', initMs));
      var uniqSteps = dayCol.aggregate_array('forecast_hours').distinct();
      var nSteps = uniqSteps.size();
      return ee.Feature(null, {
        init_date: d.format('yyyy-MM-dd'),
        n_steps: nSteps,
        complete_40: nSteps.eq(40),
        has_f18: uniqSteps.contains(18),
        has_f132: uniqSteps.contains(132),
        has_f252: uniqSteps.contains(252)
      });
    })
  );

  var nComplete40 = dayStats.filter(ee.Filter.eq('complete_40', 1)).size();
  var nHasF18 = dayStats.filter(ee.Filter.eq('has_f18', 1)).size();
  var nHasF132 = dayStats.filter(ee.Filter.eq('has_f132', 1)).size();
  var nHasF252 = dayStats.filter(ee.Filter.eq('has_f252', 1)).size();
  var incompleteDates = dayStats
    .filter(ee.Filter.lt('n_steps', 40))
    .aggregate_array('init_date')
    .slice(0, 20);

  print('[2] ' + c.tag, ee.Dictionary({
    n_days: nDays,
    complete_40_days: nComplete40,
    incomplete_days: nDays.subtract(nComplete40),
    has_f18_days: nHasF18,
    has_f132_days: nHasF132,
    has_f252_days: nHasF252,
    incomplete_sample_20: incompleteDates
  }));
});

// =========================================================================
// [3] 物理量纲、Magnus 露点反算与 ERA5-Land 交叉核验 (r1_us Lead 1)
// =========================================================================
function stepToPhysical(img) {
  var tC = img.select('temperature_2m_above_ground');
  var rh = img.select('relative_humidity_2m_above_ground').clamp(0.1, 100.0);
  // Alduchov & Eskridge (1996) Magnus 公式（误差 < 0.05 K）
  var a = 17.625;
  var b = 243.04;
  var gamma = rh.divide(100.0).log().add(tC.multiply(a).divide(tC.add(b)));
  var tdC = gamma.multiply(b).divide(ee.Image.constant(a).subtract(gamma));

  var t2mK = tC.add(273.15).rename('nwp_t2m');
  var d2mK = tdC.add(273.15).min(t2mK).rename('nwp_d2m');
  var tpMm = img.select('total_precipitation_surface').max(0.0).rename('nwp_tp');
  var ssrdWm2 = img.select('downward_shortwave_radiation_flux').max(0.0).rename('nwp_ssrd');
  return ee.Image.cat([tpMm, t2mK, d2mK, ssrdWm2]);
}

function buildSingleLead36km(initDateStr, leadDay, spec) {
  var d = ee.Date(initDateStr);
  var initMs = d.advance(12, 'hour').millis();
  var h0 = 12 + 24 * (leadDay - 1);
  var steps = [h0 + 6, h0 + 12, h0 + 18, h0 + 24];

  var leadCol = gfsCol
    .filterDate(d, d.advance(1, 'day'))
    .filter(ee.Filter.eq('creation_time', initMs))
    .filter(ee.Filter.inList('forecast_hours', steps))
    .map(stepToPhysical);

  var tpDay = leadCol.select('nwp_tp').sum().rename('nwp_tp');
  var mean3 = leadCol.select(['nwp_t2m', 'nwp_d2m', 'nwp_ssrd']).mean();
  return ee.Image.cat([tpDay, mean3])
    .setDefaultProjection(gfsProj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(spec.proj36km)
    .toFloat();
}

var specUS = getRegionSpec('r1_us');
var era5Proj = ee.Image(era5Col.filterDate('2018-08-01', '2018-08-05').first())
  .select('volumetric_soil_water_layer_1')
  .projection();

print('=== [3] Physics & Unit Cross-Check vs ERA5-Land (r1_us, Lead 1) ===');
['2019-01-15', '2021-07-15', '2024-04-15'].forEach(function(initStr) {
  var targetDate = ee.Date(initStr).advance(1, 'day');
  var nwpL1 = buildSingleLead36km(initStr, 1, specUS);

  var eImg = ee.Image(era5Col.filterDate(targetDate, targetDate.advance(1, 'day')).first());
  var landMask = eImg.select('volumetric_soil_water_layer_1').mask();
  var era536 = ee.Image.cat([
    eImg.select('total_precipitation_sum').multiply(1000.0).max(0.0).rename('met_tp'),
    eImg.select('temperature_2m').rename('met_t2m'),
    eImg.select('dewpoint_temperature_2m').rename('met_d2m'),
    eImg.select('surface_solar_radiation_downwards_sum').divide(86400.0).max(0.0).rename('met_ssrd')
  ]).updateMask(landMask).setDefaultProjection(era5Proj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject(specUS.proj36km);

  var diff = ee.Image.cat([
    nwpL1.select('nwp_tp').subtract(era536.select('met_tp')).rename('bias_tp'),
    nwpL1.select('nwp_t2m').subtract(era536.select('met_t2m')).rename('bias_t2m'),
    nwpL1.select('nwp_d2m').subtract(era536.select('met_d2m')).rename('bias_d2m'),
    nwpL1.select('nwp_ssrd').subtract(era536.select('met_ssrd')).rename('bias_ssrd'),
    nwpL1.select('nwp_t2m').subtract(era536.select('met_t2m')).abs().rename('mae_t2m'),
    nwpL1.select('nwp_d2m').subtract(era536.select('met_d2m')).abs().rename('mae_d2m'),
    nwpL1.select('nwp_ssrd').subtract(era536.select('met_ssrd')).abs().rename('mae_ssrd'),
    nwpL1.select('nwp_d2m').subtract(nwpL1.select('nwp_t2m')).rename('d2m_minus_t2m')
  ]).updateMask(era536.select('met_t2m').mask());

  var summary = ee.Image.cat([nwpL1, era536, diff]).reduceRegion({
    reducer: ee.Reducer.mean().combine(ee.Reducer.minMax(), '', true),
    geometry: specUS.region,
    crs: specUS.proj36km,
    maxPixels: 1e7
  });
  print('[3] Init ' + initStr + ' 12Z -> Target', targetDate.format('yyyy-MM-dd'), 'stats:', summary);
});

// =========================================================================
// [4] 三区 36 km 画布零缺失核验（Lead 10 末边界 f234..f252）
// =========================================================================
print('=== [4] 3-Region Canvas Coverage Check (2024-04-15 12Z, Lead 10 f234..f252) ===');
['r1_us', 'r2_au', 'r3_cn'].forEach(function(rid) {
  var sp = getRegionSpec(rid);
  var l10 = buildSingleLead36km('2024-04-15', 10, sp);
  var cnt = l10.reduceRegion({
    reducer: ee.Reducer.count(),
    geometry: sp.region,
    crs: sp.proj36km,
    maxPixels: 1e7
  });
  print('[4] ' + rid + ' expected canvas px = ' + sp.nPixels + ', observed valid px:', cnt);
});
