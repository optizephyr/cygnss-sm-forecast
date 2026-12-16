// =========================================================================
// 脚本 4B：NOAA/GFS0P25 阶段三短期天气预报（12:00 UTC，Lead 1..10）36 km 导出脚本
// 严格对应《实验设计_v2_36km.md》与《实验规范与变量约定_v2.md》（v2.3 最终冻结版）
//
// 口径与契约说明：
//   1. 数据源：`NOAA/GFS0P25`（0.25° 全球，2015-07-01 至今），采用前日 `12:00 UTC` 起报批次
//      (`creation_time = init_date + 12h`)，覆盖未来 10 个完整 UTC 日 `[t0+1 .. t0+10]`：
//        - Lead k (k = 1..10) 对应 4 个 6h 步长：[12+24*(k-1)+6, +12, +18, +24]
//        - Lead 1 = [18, 24, 30, 36]h；Lead 5 = [114..132]h；Lead 10 = [234..252]h
//   2. 变量与单位（全阶段严格锁定 `rad_mode = "ssrd"` 对齐 ERA5-Land `met_ssrd`）：
//        - `nwp_tp`   : 4 步 `total_precipitation_surface` 累加（6h 整数倍步长为独立 6h 累计，kg/m² == mm/day）
//        - `nwp_t2m`  : 4 步 `temperature_2m_above_ground + 273.15` 均值（K）
//        - `nwp_d2m`  : 逐 6h 步先由 T2m(°C) 与 RH2m(%) 按 Alduchov & Eskridge (1996) Magnus 公式
//                       反算露点并加 273.15、钳位 <= t2m，再求 4 步均值（K）
//        - `nwp_ssrd` : 4 步 `downward_shortwave_radiation_flux` 均值（W/m²）
//   3. 完整性与空间重采样：
//        - 任一 `(init_date, lead)` 严格要求 4 个不同 6h 步长且 4 波段齐全；不足 4 步整层置空
//          （导出为显式 `noData = -9999.0`，绝不用缺步半日累加污染降水或辐射）。
//        - 空间采用原生 0.25° 面积加权保守聚合 `reduceResolution(mean)` 至 36 km `EPSG:6933` 画布。
//   4. 分块导出策略（对齐 `cygnss_03_smap_l4.js` 单任务负载）：
//        - 按 8 周年 × 5 组双 Lead（`l01_02`, `l03_04`, `l05_06`, `l07_08`, `l09_10`）拆分，
//          每任务处理 <= 366 天 × 8 景 ≈ 2,928 景、输出 2,920–2,928 波段，每区共 40 任务。
//        - 波段命名：`yyyyMMdd__l{01..10}__{nwp_tp|nwp_t2m|nwp_d2m|nwp_ssrd}`。
//        - 请先运行 `cygnss_04_nwp_gfs_probe.js` 核验 2018–2026 完整率与物理量纲后再批量提交导出。
// =========================================================================

var REGION_ID = 'r1_us'; // 可切换: 'r1_us' | 'r2_au' | 'r3_cn'

// 可选分批提交过滤器（null 表示导出全部 8 年 × 5 组 = 40 任务；如需分批，例如 ['y1_2018_2019'] / ['l01_02']）
var YEAR_TAGS = null;
var LEAD_PAIR_TAGS = null;

var NO_DATA = -9999.0;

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
var GRID_X0_M = -17367530.445161499;
var GRID_Y0_M = 7314540.8306385995;

var REGIONS = {
  r1_us: {canvas_rows: [71, 126],  canvas_cols: [144, 290]}, // 55 x 146
  r2_au: {canvas_rows: [233, 335], canvas_cols: [773, 906]}, // 102 x 133
  r3_cn: {canvas_rows: [71, 149],  canvas_cols: [747, 820]}  // 78 x 73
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

var LEAD_PAIRS = [
  {tag: 'l01_02', leads: [1, 2]},
  {tag: 'l03_04', leads: [3, 4]},
  {tag: 'l05_06', leads: [5, 6]},
  {tag: 'l07_08', leads: [7, 8]},
  {tag: 'l09_10', leads: [9, 10]}
];

var GFS_RAW_BANDS = [
  'temperature_2m_above_ground',
  'relative_humidity_2m_above_ground',
  'total_precipitation_surface',
  'downward_shortwave_radiation_flux'
];

function pad2(n) {
  return n < 10 ? ('0' + n) : ('' + n);
}

function leadSteps(leadDay) {
  var h0 = 12 + 24 * (leadDay - 1);
  return [h0 + 6, h0 + 12, h0 + 18, h0 + 24];
}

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

// 仅保留 4 关键波段齐全的影像，避免偶发缺波段景中断整年任务
var gfsCol = ee.ImageCollection('NOAA/GFS0P25')
  .filter(ee.Filter.listContains('system:band_names', 'temperature_2m_above_ground'))
  .filter(ee.Filter.listContains('system:band_names', 'relative_humidity_2m_above_ground'))
  .filter(ee.Filter.listContains('system:band_names', 'total_precipitation_surface'))
  .filter(ee.Filter.listContains('system:band_names', 'downward_shortwave_radiation_flux'))
  .select(GFS_RAW_BANDS);

var gfsProj = ee.Image(
  gfsCol
    .filterDate('2021-07-15', '2021-07-16')
    .filter(ee.Filter.eq('forecast_hours', 24))
    .first()
).select('temperature_2m_above_ground').projection();

print('[cygnss_04_nwp_gfs] Region:', spec.id, 'Expected (H x W):', spec.height, 'x', spec.width);
print('[cygnss_04_nwp_gfs] Native GFS projection:', gfsProj);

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

var emptyLead4 = ee.Image.constant([0, 0, 0, 0])
  .toFloat()
  .updateMask(ee.Image(0))
  .reproject(spec.proj36km);

function buildOneLeadImg(dayInitCol, dateStr, leadDay) {
  var leadTag = 'l' + pad2(leadDay);
  var steps = leadSteps(leadDay);
  var leadCol = dayInitCol.filter(ee.Filter.inList('forecast_hours', steps));

  var outBands = ee.List(['nwp_tp', 'nwp_t2m', 'nwp_d2m', 'nwp_ssrd']).map(function(v) {
    return dateStr.cat('__').cat(leadTag).cat('__').cat(v);
  });

  var hasExact4 = leadCol.size().eq(4)
    .and(leadCol.aggregate_array('forecast_hours').distinct().size().eq(4));

  var leadImg = ee.Image(ee.Algorithms.If(
    hasExact4,
    (function() {
      var physCol = leadCol.map(stepToPhysical);
      var tpDay = physCol.select('nwp_tp').sum().rename('nwp_tp');
      var mean3 = physCol.select(['nwp_t2m', 'nwp_d2m', 'nwp_ssrd']).mean();
      return ee.Image.cat([tpDay, mean3])
        .setDefaultProjection(gfsProj)
        .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
        .reproject(spec.proj36km)
        .toFloat();
    })(),
    emptyLead4
  ));

  return leadImg.rename(outBands);
}

function buildGfsLeadPairStack(startStr, endStr, leads) {
  var startDate = ee.Date(startStr);
  var endDate = ee.Date(endStr);
  var nDays = endDate.difference(startDate, 'day').round();

  var pairSteps = leadSteps(leads[0]).concat(leadSteps(leads[1]));
  var subCol = gfsCol
    .filterDate(startDate, endDate)
    .filter(ee.Filter.inList('forecast_hours', pairSteps));

  var dailyList = ee.List.sequence(0, nDays.subtract(1)).map(function(offset) {
    var d = startDate.advance(ee.Number(offset), 'day');
    var dateStr = d.format('yyyyMMdd');
    var initMs = d.advance(12, 'hour').millis();
    var dayInitCol = subCol.filter(ee.Filter.eq('creation_time', initMs));

    var imgA = buildOneLeadImg(dayInitCol, dateStr, leads[0]);
    var imgB = buildOneLeadImg(dayInitCol, dateStr, leads[1]);
    return ee.Image.cat([imgA, imgB]);
  });

  return ee.ImageCollection.fromImages(dailyList)
    .toBands()
    .regexpRename('^[^_]+_', '')
    .unmask({value: NO_DATA, sameFootprint: false})
    .toFloat();
}

var nSubmitted = 0;
for (var i = 0; i < YEAR_CHUNKS.length; i++) {
  var c = YEAR_CHUNKS[i];
  if (YEAR_TAGS !== null && YEAR_TAGS.indexOf(c.tag) === -1) {
    continue;
  }
  for (var j = 0; j < LEAD_PAIRS.length; j++) {
    var lp = LEAD_PAIRS[j];
    if (LEAD_PAIR_TAGS !== null && LEAD_PAIR_TAGS.indexOf(lp.tag) === -1) {
      continue;
    }
    var prefix = 'nwp_gfs_' + spec.id + '_' + c.tag + '_' + lp.tag;
    Export.image.toDrive({
      image: buildGfsLeadPairStack(c.start, c.end, lp.leads),
      description: prefix,
      folder: 'cygnss_36km_' + spec.id,
      fileNamePrefix: prefix,
      region: spec.region,
      crs: spec.crs,
      crsTransform: spec.crsTransform,
      maxPixels: 1e10,
      fileFormat: 'GeoTIFF',
      formatOptions: {noData: NO_DATA}
    });
    nSubmitted++;
  }
}
print('[cygnss_04_nwp_gfs] Export tasks queued for ' + spec.id + ':', nSubmitted);
