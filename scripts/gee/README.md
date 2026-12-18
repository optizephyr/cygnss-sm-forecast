# Google Earth Engine (GEE) 数据预处理与导出脚本

本目录保存与 GEE Code Editor 严格同步的 JavaScript 导出脚本（已结合两轮代码审阅与 GEE 实测探针完成全部修复，待按新版重导正式实验数据）。

## 脚本清单

| 文件 | 对应数据与输出波段 | 任务数 / 区 | 使用状态 |
| :--- | :--- | :---: | :--- |
| `cygnss_00_diagnostic_probe.js` | 全套只读实测诊断探针（SoilGrids 投影与误差、DEM 90 m 真值对比、STATIC/LAI/冻土、ERA5 8 年极值与气象重采样对照、SMAP L4 8 时次完整性） | 0（Console 只读） | 已于 GEE 实测运行完毕 |
| `cygnss_01_static.js` | MERIT DEM（`elev_mean`, `elev_std`）+ SoilGrids 2.0 0–30 cm（`sand`, `clay`, `bdod`）+ `ERA5_LAND/STATIC`（`land_frac`, `lake_cover`, `glacier_mask`）+ 训练集加权 `lai_clim`、`era5_valid_frac`、`st4_train_max` | 2（Step 1 Asset）+ 1（Step 2 Drive） | **正式修订版**（需按两阶段重导） |
| `cygnss_02_era5_land.js` | ERA5-Land 8 周年逐日目标三层（`era5_sm_surf/shal/root`，质控 `[0, 0.80]` 保留有机土）+ 阶段二 5 通道气象（`met_tp/t2m/d2m/ssrd/ssr`，统一面积加权平均） | 16（8 target + 8 met） | **正式修订版**（补 `noData=-9999` 与 `met_ssr`） |
| `cygnss_03_smap_l4.js` | SMAP L4 v8（`NASA/SMAP/SPL4SMGP/008`）逐日表层与根区（`smapl4_sm_surf/root`，**方案 B：GEE 面积加权保守聚合**） | 8 | **方案 B 修订版**（严格 8 时次 + 逐 3h `[0, 1.0]` + 双层独立 $\ge 50\%$ 覆率） |
| `cygnss_04_nwp_gfs_probe.js` | 阶段三 NOAA GFS 0.25°（`NOAA/GFS0P25`）第 0 批只读探针（8 年 12Z `f018..f252` 完整率审计、Magnus 露点与物理量纲 vs ERA5-Land 交叉核验、三区画布零缺失核验） | 0（Console 只读） | **第 0 批探针**（导出前必跑） |
| `cygnss_04_nwp_gfs.js` | 阶段三 NOAA GFS 0.25°（`NOAA/GFS0P25`）`12:00 UTC` Lead 1–10 逐日预报（`nwp_tp`, `nwp_t2m`, `nwp_d2m`, `nwp_ssrd`，锁定 `rad_mode="ssrd"`） | 40（8 年 × 5 双 Lead） | **方案 A 正式版**（严格 4 步/Lead + Magnus 露点 + 显式 `noData=-9999`） |

> 注 1（阶段三天气预报）：阶段三短期天气预报现优先采用 **GEE `NOAA/GFS0P25` 方案 A**（`cygnss_04_nwp_gfs_probe.js` 核验后用 `cygnss_04_nwp_gfs.js` 导出，再用 `make ingest-nwp-gee REGION={region}` 或 `python -m src.data.ingest_nwp_gee --region {region}` 入库至 `nwp_daily.zarr`，全阶段锁定 `rad_mode="ssrd"` 对齐 `met_ssrd`）；本地 [src/data/download_nwp.py](../../src/data/download_nwp.py)（ECDS TIGGE / AWS GFS URL 构造）仍完整保留作契约测试与离线备选。
>
> 注 2（SMAP L4 方案 A vs 方案 B）：GEE 托管的 `NASA/SMAP/SPL4SMGP/008` 经实测为 `~10.59 km EPSG:4326`，无法执行原生 9 km EASE-Grid 2.0 精确 4×4 聚合。若论文强调原生严格 4×4 嵌套，请优先采用 **方案 A**（经 NASA OPeNDAP / Harmony 按区域与变量裁剪 `SPL4SMGP` v008——实测单景原包 `142.7 MiB / 149.6 MB`，23,384 景整球约 `3.18–3.21 TiB` 即 `3.50–3.52 TB`——再用 [src/data/smap_l4_native.py](../../src/data/smap_l4_native.py) 聚合入库）；若采用 GEE，则须使用修订后的 `cygnss_03_smap_l4.js`（方案 B）并在方法章节如实标注面积加权聚合口径。

## 关键实测约定与修订要点

1. **EASE-Grid 2.0 (`EPSG:6933`) 投影与严格嵌套两阶段静态聚合**：
   * 全部脚本使用实测等价的 OGC WKT 配合 `crsTransform` 锁定精确 `canvas` 网格（`r1_us: 55×146`、`r2_au: 102×133`、`r3_cn: 78×73`）。
   * 经 GEE 全画布实测，90 m DEM 与 250 m SoilGrids（原生投影实测为 `World_Mollweide`）直接聚合至 36 km 会触发 `Reprojection output too large`；`cygnss_01_static.js` 改为严格 36×36 嵌套中间等面积网格（$\Delta x_{\text{mid}} = 36032.220840584 / 36 = 1000.89502335\;\text{m}$）：先以 `STAGE = 'step1_export_mid_assets'` 用 `Float64` + 中心化二阶矩导出中间 Asset（DEM 保留块内方差，抽样样区实测误差 `< 0.09 m`；SoilGrids 原生 250 m 先求公共掩码，抽样样区实测误差 `< 0.008%`），完成后切至 `STAGE = 'step2_export_static_36km'` 导出最终 36 km GeoTIFF。
2. **陆地覆盖率、冻土与植被覆盖度加权 LAI**：
   * `land_frac`、`lake_cover`、`glacier_mask` 直接来自官方 `ECMWF/ERA5_LAND/STATIC`（海面置 `0` 参与 36 km 分母）；
   * 实测表明 `r3_cn` 中 `glacier_mask = 0` 但深层土温存在多年低于 `0°C` 的像元（`r1_us / r2_au` 为 `0`），因此额外导出**严格训练集时段**各原生像元 5 年最高深层土温的 36 km 空间均值 `st4_train_max`（$\operatorname{Mean}_{36\text{km}}[\max_t T_{\text{st4},i}]$），用作冻土辅助筛查指标（不可直接等同多年冻土真实分布，正式掩码须叠加独立多年冻土图核验）；
   * `lai_clim` 修正为高低植被覆盖度加权 `cvh * lai_hv + cvl * lai_lv`（原直接相加在 `r1_us / r3_cn` 高估近 1 倍）。
3. **ERA5-Land / SMAP L4 工程上限与气象重采样统一**：
   * 实测证实三区 `era5_sm_*` 在有机土区可达 `0.766 m³/m³`（真实 `r3_cn` y8 36 km 文件实测 86 天超过 `0.70`、最高 `0.7466`），ERA5-Land 8 年原生日降水可达 `618 mm/day`（36 km 空间均值上界 `587 mm/day`）；SMAP L4 真实原生 `.h5` 与 GEE 均实测存在 `0.909–0.932 m³/m³` 根区输出（高于文件属性 `valid_max = 0.90`）。脚本与本地入库已同步将工程上限设为 `sm_era5 ≤ 0.80`、`sm_smapl4 ≤ 1.0`（并记录 `> 0.90` 标志供敏感性检验）、`tp ≤ 1000 mm/day`。
   * 实测发现默认双线性重采样存在尺度依赖，且结果与强制原生分辨率插值存在明显差异；为统一气象强迫与土壤湿度的空间代表性，新版 `cygnss_02_era5_land.js` 全部 5 个气象波段统一采用显式陆地掩码加权 `reduceResolution(mean)`，同时归档 `met_ssrd` 与 `met_ssr` 以适配 GFS / TIGGE 双短波口径。
4. **显式缺失值与强门禁入库**：
   * 全部 GeoTIFF 统一采用 `.unmask({value: -9999, sameFootprint: false}).toFloat()` + `formatOptions: {noData: -9999}`；
   * 正式模式下 `make ingest-gee REGION={region}` 强制校验 `EPSG:6933` 投影、显式 `noData = -9999`、11 静态波段、5 气象波段、8 文件 / 2,923 唯一日期 / 零重复 / 零未声明整日全 `NaN`，且默认跳过 GEE `smapl4_*.tif`（防误覆盖原生 4×4；启用 GEE 方案 B 须显式传 `--smapl4-source gee`，跨源替换须传 `--force-smapl4-source-switch`）；复用经实测无零值污染的旧版 `era5_target` 需显式传 `--allow-legacy-era5-target`。

## SMAP L4 入库与复用

* **旧库保护**。若 `target_daily.zarr` 已有 SMAP L4 数据或根区标志，但缺少 `smapl4_source`，两个入口都会拒绝覆盖。确认可以替换后，再向对应入库命令传入 `--force-smapl4-source-switch`。仅含 ERA5 的旧库可直接追加 SMAP L4。
* **并发写入**。同一输出目录的两个入库入口共用 `.target_daily.zarr.lock`。GEE 在写入任何产品前检查来源，并持锁至整批结束。原生数据在锁外聚合，提交前重新加锁并复核来源。来源冲突会提前终止入库。其他错误仍按单个 Zarr 处理，已经写入的其他产品不会自动回滚。
* **超限统计**。原生入库分别在表层和根区记录 `n_36km_blocks_any_3h_gt090`。同一天同一层的一个有效 36 km 网格内，只要有参与聚合的 9 km 像元在任一时次超过 0.90，就计一次。缺时次的像元和覆盖率不足的网格不计入。根区另存逐日标志 `smapl4_root_gt090_flag`。旧库的表层计数需重新入库才会更新。
