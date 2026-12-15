// =========================================================================
// 脚本 3：SMAP L4 (SPL4SMGP v8) 逐日表层与根区土壤湿度导出（方案 B：GEE 面积加权保守聚合）
// 严格对应《实验规范与变量约定_v2.md》（v2.1 审阅与 GEE 实测修订版）
//
// 口径说明：
//   - GEE 托管的 `NASA/SMAP/SPL4SMGP/008` 已在入库前经 GDAL 重投影为 `~10.59 km EPSG:4326`，
//     因此本脚本执行的是面积加权保守聚合（方案 B）。
//   - 若需严格原生 9 km EASE-Grid 2.0 精确 4x4 嵌套块均值（方案 A），请通过 NASA Harmony/OPeNDAP
//     裁剪下载原生 HDF5 并使用本地 `src/data/smap_l4_native.py` 聚合。
//
// 实测修订要点：
//   1. 严格校验每日无重复 8 个 3h 时次（01:30..22:30 UTC；GEE 实测 2018-08-01..2026-08-01 全部
//      2,923 天精确为 23,384 景、0 缺失天）。
//   2. 逐 3h 景在求日均前独立质控至工程体积含水率上限 [0.0, 1.0] m³/m³（保留真实文件 >0.90 输出供敏感性分析），并要求逐像元、逐波段有效步数 == 8。
//   3. 表层 (`sm_surface`) 与根区 (`sm_rootzone`) 各自独立计算 36 km 有效覆盖率（>= 50%）。
//   4. 显式导出缺失值 `noData = -9999` + `.toFloat()`。
// =========================================================================

var REGION_ID = 'r1_us'; // 可切换: 'r1_us' | 'r2_au' | 'r3_cn'

var NO_DATA = -9999.0;
var SM_SMAPL4_MAX = 1.0; // 工程上限（保留真实输出中 >0.90 的高含水像元，入库端记录 >0.90 标志供敏感性分析）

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

var TRAIN_START = '2018-08-01';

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
var smapL4Col = ee.ImageCollection('NASA/SMAP/SPL4SMGP/008')
  .select(['sm_surface', 'sm_rootzone']);

var smapL4Proj = ee.Image(smapL4Col.filterDate(TRAIN_START, '2018-08-05').first())
  .select('sm_surface')
  .projection();

print('[cygnss_03_smap_l4] Region:', spec.id, 'Expected (H x W):', spec.height, 'x', spec.width);
print('SMAP L4 2018-08-01..2026-08-01 total images (expected 23384):',
  smapL4Col.filterDate('2018-08-01', '2026-08-02').size());
print('SMAP L4 latest available timestamp:',
  ee.Date(smapL4Col.sort('system:time_start', false).first().get('system:time_start')).format('yyyy-MM-dd HH:mm'));

function aggregateValidLayer(layerImg) {
  var validFrac = layerImg.mask().unmask(0).toFloat()
    .setDefaultProjection(smapL4Proj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256})
    .reproject(spec.proj36km);

  return layerImg
    .setDefaultProjection(smapL4Proj)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256})
    .reproject(spec.proj36km)
    .updateMask(validFrac.gte(0.50));
}

function buildSmapL4Stack(startStr, endStr) {
  var startDate = ee.Date(startStr);
  var endDate = ee.Date(endStr);
  var nDays = endDate.difference(startDate, 'day').round();
  var subCol = smapL4Col.filterDate(startDate, endDate);

  var emptySmap = ee.Image.constant([0, 0])
    .toFloat()
    .updateMask(ee.Image(0))
    .reproject(spec.proj36km);

  var dailyList = ee.List.sequence(0, nDays.subtract(1)).map(function(offset) {
    var d = startDate.advance(ee.Number(offset), 'day');
    var dateStr = d.format('yyyyMMdd');
    var dayCol = subCol.filterDate(d, d.advance(1, 'day'));

    var outBands = ee.List(['smapl4_sm_surf', 'smapl4_sm_root']).map(function(b) {
      return dateStr.cat('__').cat(b);
    });

    var hasExact8 = dayCol.size().eq(8)
      .and(dayCol.aggregate_array('system:time_start').distinct().size().eq(8));

    var dayImg = ee.Image(ee.Algorithms.If(
      hasExact8,
      (function() {
        // 逐 3h 影像在日均前按物理范围 [0.0, 1.0] 独立质控（兼容实测 0.9316 泥炭土）
        var qcCol = dayCol.map(function(img) {
          var s = img.select('sm_surface');
          s = s.updateMask(s.gte(0.0).and(s.lte(SM_SMAPL4_MAX)));
          var r = img.select('sm_rootzone');
          r = r.updateMask(r.gte(0.0).and(r.lte(SM_SMAPL4_MAX)));
          return ee.Image.cat([s, r]);
        });

        var cnt = qcCol.count().setDefaultProjection(smapL4Proj);
        var meanDay = qcCol.mean().setDefaultProjection(smapL4Proj);

        var surfDaily = meanDay.select('sm_surface').updateMask(cnt.select('sm_surface').eq(8));
        var rootDaily = meanDay.select('sm_rootzone').updateMask(cnt.select('sm_rootzone').eq(8));

        return ee.Image.cat([
          aggregateValidLayer(surfDaily),
          aggregateValidLayer(rootDaily)
        ]).toFloat();
      })(),
      emptySmap
    ));

    return dayImg.rename(outBands);
  });

  return ee.ImageCollection.fromImages(dailyList)
    .toBands()
    .regexpRename('^[^_]+_', '')
    .unmask({value: NO_DATA, sameFootprint: false})
    .toFloat();
}

for (var i = 0; i < YEAR_CHUNKS.length; i++) {
  var c = YEAR_CHUNKS[i];

  Export.image.toDrive({
    image: buildSmapL4Stack(c.start, c.end),
    description: 'smapl4_' + spec.id + '_' + c.tag,
    folder: 'cygnss_36km_' + spec.id,
    fileNamePrefix: 'smapl4_' + spec.id + '_' + c.tag,
    region: spec.region,
    crs: spec.crs,
    crsTransform: spec.crsTransform,
    maxPixels: 1e10,
    fileFormat: 'GeoTIFF',
    formatOptions: {noData: NO_DATA}
  });
}
