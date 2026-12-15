# Google Earth Engine (GEE) 数据预处理与导出脚本

本目录保存与 GEE Code Editor（`users/optizephyr/smapl4:cygnss_36km/`）严格同步的 JavaScript 导出脚本，均已实测通过并完成 `r1_us` 全套导出。

## 脚本清单

| 文件 | 对应数据与输出波段 | 任务数 / 区 | 使用状态 |
| :--- | :--- | :---: | :--- |
| `cygnss_01_static.js` | MERIT DEM（`elev_mean`, `elev_std`）+ SoilGrids 2.0 0–30 cm（`sand`, `clay`, `bdod`）+ ERA5-Land 训练集（`lai_clim`, `land_frac`） | 1 | **正式使用**（`r1_us` 已完成，耗时 42s） |
| `cygnss_02_era5_land.js` | ERA5-Land 8 周年逐日目标三层（`era5_sm_surf/shal/root`）+ 阶段二 4 核心气象（`met_tp/t2m/d2m/ssrd`） | 16 | **正式使用**（`r1_us` 16/16 已完成） |
| `cygnss_03_smap_l4.js` | SMAP L4 v8（`NASA/SMAP/SPL4SMGP/008`）8 周年逐日表层与根区（`smapl4_sm_surf/root`） | 8 | **正式使用**（`r1_us` 8/8 已完成） |

> 注：阶段三逐日短期天气预报（ECMWF TIGGE / 外部 NOAA GFS）**不通过 GEE 下载**，统一由本地 [src/data/download_nwp.py](../../src/data/download_nwp.py) 从外部平台获取。

## 关键实测约定
1. **EASE-Grid 2.0 (`EPSG:6933`) 投影**：GEE GeoTools 后端无法直接解析简写 `'EPSG:6933'`，全部脚本统一使用实测等价的 OGC WKT（`PROJECTION["Cylindrical_Equal_Area"]`, `standard_parallel_1 = 30`）配合 `crsTransform` 锁定精确 `canvas` 网格（`r1_us: 55×146`、`r2_au: 102×133`、`r3_cn: 78×73`）。
2. **静态聚合防单瓦片超限**：`cygnss_01_static.js` 通过 `ee.ImageCollection([img]).mosaic().setDefaultProjection('EPSG:4326', null, 1000)` 调用 MERIT DEM 与 SoilGrids 内置 1 km 均值金字塔再聚合至 36 km，避免 90 m 底层像素触发 `Reprojection output too large`。
3. **跨区域复用**：扩展至 `r2_au`（澳大利亚）或 `r3_cn`（中国区）时，只需将各脚本顶部 `REGION_ID` 改为 `'r2_au'` 或 `'r3_cn'` 后在 GEE Code Editor 运行并提交任务即可；导出的 GeoTIFF 放入 `data/raw/gee_exports/cygnss_36km_{region}/` 后运行 `make ingest-gee REGION={region}` 即可免重采样入库为标准 Zarr。
