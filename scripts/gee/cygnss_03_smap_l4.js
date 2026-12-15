// =========================================================================
// 脚本 3：SMAP L4 (SPL4SMGP v8) 逐日表层与根区土壤湿度导出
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
print('SMAP L4 latest available date:',
  ee.Date(smapL4Col.sort('system:time_start', false).first().get('system:time_start')).format('yyyy-MM-dd'));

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

    var dayImg = ee.Image(ee.Algorithms.If(
      dayCol.size().gt(0),
      (function() {
        // GEE 托管的 SPL4SMGP/008 为 ~9 km EPSG:4326，面积加权保守聚合至 36 km EPSG:6933
        var mean9km = dayCol.mean().setDefaultProjection(smapL4Proj);

        var surfValid = mean9km.select('sm_surface');
        surfValid = surfValid.updateMask(surfValid.gte(0.0).and(surfValid.lte(0.70)));
        var rootValid = mean9km.select('sm_rootzone');
        rootValid = rootValid.updateMask(rootValid.gte(0.0).and(rootValid.lte(0.70)));

        var validBoth = ee.Image.cat([surfValid, rootValid]).setDefaultProjection(smapL4Proj);

        var validFrac = surfValid.mask().unmask(0).toFloat()
          .setDefaultProjection(smapL4Proj)
          .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256})
          .reproject(spec.proj36km);

        return validBoth
          .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 256})
          .reproject(spec.proj36km)
          .updateMask(validFrac.gte(0.50))
          .toFloat();
      })(),
      emptySmap
    ));

    return dayImg.rename(outBands);
  });

  return ee.ImageCollection.fromImages(dailyList)
    .toBands()
    .regexpRename('^[^_]+_', '')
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
    fileFormat: 'GeoTIFF'
  });
}
