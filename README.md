# CYGNSS L3 36 km 土壤湿度时空预测项目

对应实验设计方案 [实验设计_v2_36km.md](实验设计_v2_36km.md) 与工程契约 [实验规范与变量约定_v2.md](实验规范与变量约定_v2.md)。

## 快速跨机迁移指南

### 1. 克隆 / 拷贝代码到新机器
大体积数据（`data/`、`outputs/`）与本机密钥（`.env`）均由 `.gitignore` 排除，代码仓库极轻量，可直接 `git clone` 或拷贝源码目录。

### 2. 一键初始化环境（推荐 `uv`，HPC 可回退 `conda`）
```bash
# 仅核心训练/预处理/单测依赖
bash scripts/bootstrap_env.sh

# 包含外部数据下载（earthaccess / cdsapi / ecmwf）与可视化依赖
bash scripts/bootstrap_env.sh --all
```
> **Linux NVIDIA GPU 服务器补充**：若需指定 CUDA 版本 PyTorch，在 `bootstrap_env.sh` 后执行：
> `uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124 --reinstall`

### 3. 配置本机数据盘路径（零硬编码）
编辑 `.env`（由 `.env.example` 自动生成），按新机器磁盘规划覆盖路径：
```env
CYGNSS_DATA_ROOT=/mnt/data/cygnss_36km/data
CYGNSS_OUTPUTS_ROOT=/mnt/data/cygnss_36km/outputs
```
也可直接将大容量目录软链到项目内 `data/` 或 `outputs/`，不改任何代码。

### 4. 同步大体积数据（可选）
```bash
# 将本地预处理好的 Zarr 推送至 GPU 服务器
bash scripts/sync_data.sh push user@gpu-server:/path/to/cygnss-sm-forecast processed
```

### 5. 将 Google Drive 导出的 GEE GeoTIFF 入库为标准 Zarr
将 GEE 导出的 `cygnss_36km_r1_us/` 目录放到 `data/raw/gee_exports/cygnss_36km_r1_us/`（或配置 `.env` 中的 `CYGNSS_GEE_EXPORTS_DIR`），然后执行：
```bash
make ingest-gee REGION=r1_us
```

### 6. 运行上线前 6 条门禁单测
```bash
make test
```

## 目录约定
* `configs/constants.py`：全局网格、时间划分、特征顺序与 `run_id` 唯一真源
* `configs/paths.py`：跨机路径解析器（自动读取 `.env`）
* `configs/experiments.yaml`：实验 1–5 批处理配置清单
* `scripts/`：环境初始化脚本（`bootstrap_env.sh`）、跨机同步脚本（`sync_data.sh`）及与 GEE 端同步的导出脚本（`scripts/gee/`）
* `src/utils/`：随机种子、EASE-Grid 2.0 精确网格、因果时间轴、Zarr 读写封装
* `src/data/`：GEE GeoTIFF 入库、NASA Earthdata / 外部 NWP 下载、保守重采样、零泄漏统计拟合、5 通道缺测编码与 Dataset
* `src/models/` / `src/train/` / `src/eval/`：LightGBM / LSTM / U-Net / EA-LSTM 模型、训练循环与评估/Bootstrap/反事实消融
* `src/tests/test_contracts.py`：6 条强制门禁单元测试

## 从日产品到训练样本

在项目根目录激活项目环境。以下命令假定 GEE 静态、目标、气象与 12Z GFS 已完成三区入库。可用 `--region r1_us` 限定单区，卫星另支持 `--product cyg|smap|amsr2`。

```bash
mkdir -p outputs/eval
python -m scripts.verify_raw_probes daily > outputs/eval/daily_probes.json
python -m src.data.satellites
for region in r1_us r2_au r3_cn; do
    python -m src.data.smap_l4_native ingest --region "$region" --src-dir "data/raw/smap_l4_v8/$region"
done
python -m src.data.land
python -m src.data.insitu
python -m src.data.fit_region
```

卫星和统计脚本拒绝覆盖完成的 Zarr。同一批源文件中断后可重跑相同命令，从 `.partial` 继续。源文件、掩码或处理规则变化时使用新的输出目录重新计算，避免复用旧断点。原生 L4 每个区域单独指定裁剪目录，避免与其他区域或全球样例出现重复时次。

### 文件与处理口径

- `processed/{region}/{cyg,smap,amsr2}_daily.zarr` 保存完整 UTC 日历、`cyg_sm`、`smap_sm`、`amsr2_sm` 和 `amsr2_vod`。缺测保留 NaN，缺日、越界、同轨重复清单保存在组属性。CYGNSS 实文件未提供独立 QC 位，按填充值和 0–0.70 范围过滤，南北翻转后覆盖全球行 77–328、列 120–921。SMAP AM 和 PM 各保留推荐标志 0 或 8。AMSR2 按 [NASA LPRM 手册 §3.4](https://docserver.gesdisc.eosdis.nasa.gov/public/project/hydrology/README_LPRM.pdf#page=14) 区分 X 和 C 波段。SM 与 VOD 均忽略 C1/C2 专属位值 4、8、32、64，排除 X 负光学厚度（2）、无有效数据（128）、冰（256）、未处理（512）和未知位。X 高光学厚度（16）仅对 SM 剔除，VOD 保留非负有限值。先按元数据解码百分数，同轨同日先平均，再按 A/D 等权合并有效值，最后重采样。
- 规则经纬度网格的重叠长度在 EPSG:6933 计算。AMSR2 缓存完整 CSR，GMIA 和 PROBA-V 缓存行列两个因子，用 `build_conservative_weights(..., factorized=True)` 读取。UiO 北半球 EPSG:3995 栅格以投影四角多边形近似曲边，缓存裁剪窗口的面积矩阵。
- `static.zarr` 内口径 A 按 ROI 和像元中心归属筛选，Natural Earth ADM0_A3 对 R1、R2、R3 分别取 USA、AUS、CHN/HKG/MAC/TWN，`*_mask_box` 保留整框敏感性。默认水体和冻土剔除条件分别为湖泊覆盖 ≥ 0.5、UiO 概率 ≥ 0.5 或训练期深层土温最高值低于 273.15 K。澳洲无 UiO 覆盖。口径 B 另要求训练期原始 CYGNSS 至少 274 天。分层边界只用 B 拟合，再应用于整框陆地。缺失或不适用为 -1，分箱从 0 开始。土壤记忆取季节距平 AR(1) 的 -1/log(φ) 天，限 0 < φ < 1。按土层分别计算记忆四分位、VOD 四分位、地形标准差三分位，以及耕地占比 ≥ 50% 时的灌溉比例高低组（高组 > 20%）。`smm_q_bin` 默认为表层。
- `insitu/{region}/sites_daily.parquet` 含逐层有效小时、站点准入、数据来源（`data_source`）和实际深度配对。SCAN 英寸层就近匹配标准层。OzNet 优先读取官方归档 `data/raw/ismn_insitu/r2_au/oznet_official/`（通过 `python -m src.data.download_oznet` 下载 Y1–Y13 2018–2025 季度 `.xls`，有失败默认非零退出，可加 `--allow-partial`）；按元数据将时间戳先归属到前 20 分钟区间起点并由 AEST UTC+10 转 UTC、`%vol` 转 $\text{m}^3/\text{m}^3$、剔除 `-99` 与归零异常，并按站点、日期与深度与旧版 ISMN ZIP 合并（官方有效观测优先，缺失处由 ISMN 补齐）。表层优先取 2.5 cm 土温，其他层优先取 15 cm，有缺失探针时取最近的可用土温探针并在 `sm_to_ts_cm` 记录实际探针与回退小时数。按 8 月起始的训练年度统计覆盖。新增的 `SITE_MIN_TRAIN_DAYS_PER_YEAR` 默认 180 天，至少 3 个合格年度，独立于测试期 180 天配对要求。100 cm 探针覆盖不足时，仅当 5/10/20/50 cm 同日有效覆盖满足训练和测试门槛，才对整段采用代理剖面。逐站表保留不完整剖面与域外站点，双轨表只保留口径 A 内三类剖面，记录参与站网和口径 B 归属。双轨按像元、剖面类别及日期聚合，物理表含训练期同期分位。净变化用 `src.data.insitu.paired_change` 从逐站表计算。无合格站时保留空参照表。
- `stats/{region}/train.zarr` 按变量分组。NWP 每个 `lead_1` 到 `lead_10` 子组按预报有效日拟合。ERA5、GFS 和替换场均在 `canvas_land_mask` 内对邻域降水做有限值 3×3 平均，再做 log1p。静态均值、标准差及逐层逐提前期物理净变化绝对值中位数基于口径 B。阈值数组索引为提前期减一。

### 模型接口

```python
from src.data.dataset import PixelSequenceDataset, UNetPatchDataset, lightgbm_batches

ds = PixelSequenceDataset("r1_us", "s3", "rt3_cyg_smap", "train",
                          depth="root", latencies={"cyg": 2, "smap": 1})
history, future, static, target = ds[0]
patch, center_label, mask = UNetPatchDataset(ds)[0]
features, targets_by_lead = next(lightgbm_batches(ds))
```

按参考日分块采样可复用整场缓存。输入缺失在标准化后补零，`ds.missing_inputs` 按日记录当前分析掩码内各通道缺失数。阶段三 `missing_nwp_by_lead` 记录逐提前期缺测像元数。默认仅在训练时将未来气象不完整的对应标签设为 NaN，`mask_missing_nwp=False` 可复现原补零策略。像元训练可用 `src.train.trainer.masked_l1_loss` 或 `pinball_loss`，全无有效标签的批次需跳过。目标不截断，损失和树模型拟合需逐提前期筛除非有限标签。U-Net 训练时打乱合格窗口，输出取中心 16×16 计算损失，推理时按日将整组 32×32 输出交给 `mosaic`。口径 A、整框和严格中心敏感性分别用 `scope="A"`、`full_box=True`、`strict_center=True`。三窗交集和隔离验证用 `common_windows=True`、`isolated=True`。阶段三支持 `hist_met_mode="fixed"` 或 `"rolling"`，`swap_rain=True` 只替换近五天历史降水并复用原 NWP 参数。`lead0=True` 只返回参考日标签并关闭未来输入。

完成卫星、L4 和静态入库后，可运行 `python -m scripts.verify_daily_pipeline --region r1_us --smoke`。它核对原始日数、掩码和物理范围，并在临时目录选取真实 3×3 小块拟合全时间轴、读取三个阶段的样本，退出时清理临时统计量。去掉 `--region` 可核验三区。阶段三可用 `ds.rain_diagnostics(ds.refs[0])` 取得五天逐日降水、绝对误差和、有符号总偏差和训练期四分位标签。


### 复核后的数据版本

卫星以 32 日分块、Zstd 3 和 BITSHUFFLE 写入，组属性 `qc_version=2`。AMSR2 可用 `--workers 4` 并行读取。旧版 AMSR2 必须从原始数据重建，随后重新生成静态、站网与训练统计，旧版统计不适用于新的降水邻域和国界。各阶段请在相同版本数据上执行。
静态图层的 `smm_tau_flag_{layer}` 用 0、1、2 分别表示正常、超过 365 天、无法估计，不截断原值。组属性记录记忆异常数、灌溉分层样本数和主域及整框掩码像元数。灌溉组不足 50 个像元会告警，评估时仍须按实际有效像元数执行门槛。

### 第 1–3 批正式运行

在仓库根目录先预览配置。去掉 `--dry-run` 即开始训练并评估验证集。三个入口默认使用 42、1024、2026 三个种子和 surf、shal、root 三层。仅显式指定 `--test` 时才生成测试集预测并评估测试集。

```bash
.venv/bin/python -m scripts.run_batch1_formal --dry-run
.venv/bin/python -m scripts.run_batch2_operational --dry-run
.venv/bin/python -m scripts.run_batch3_cross_region --dry-run
```

- 第 1 批运行 R1 基线、实验 1–3 和 5A。第 2 批运行 R1 模型升级、实验 4 和 5B。第 3 批在 R2 和 R3 分别本地重训，R3 无站点时保留空表列契约。
- 可用 `--parts standard upgrade sparse operational` 选取子任务，用 `--models`、`--depths`、`--seeds` 缩小范围。选定模型所需的 LightGBM 初值仍会生成。完整延迟网格会产生大量模型与 Zarr，请按可用算力和存储分批运行。已完成且 SHA、模型和所需预测字段匹配的训练会跳过。
- 默认 80 轮上限，正式日期块 Bootstrap 默认 10,000 次。调试时可用 `--epochs 1 --resamples 50`。批处理按运行目录名在 `outputs/eval/formal/<region>/<depth>/<split>/` 写入四张标准表。加 `--events` 另存逐像元干湿事件的逐日分数、机会、命中、边界截尾及未匹配警报轨计数。
- 实验 3 先平均种子预测，再分别在两个四组共同样本上计算配对增益和交互项。九组汇总写入 `s2/<model>/factorial.json`。固定序列结论仅适用于设计中指定的 R1 主模型和土层，探索性检验另看 BH 校正值。
- 实验 4 先平均所选种子的预测场，再计算各土层、气象模式、最大年龄、轨道、SMAP 延迟与提前期的误差和边界。每条曲线对 8 档 CYGNSS 延迟采用单侧 95% Bonferroni 同时上界，逆向定位持续低于 0.002 m³/m³ 的边界。见 `e4/.../curve.json` 与 `cyg*/rain_lead*.parquet`。替换诊断按四组共同有效样本计算，结合 `both_improved` 与站点 `direction_consistent` 解读配对差。
- 单次训练使用 `python -m src.train.run_train --help`。U-Net 的样本预算按每块 256 个中心位置换算，批大小上限为 32 个 patch。5B 相位从整段日历第 0 日开始计，取值为 0 至间隔减 1。
- 单次评估使用 `python -m src.eval.run_eval --preds <预测目录> --lead0-preds <初值目录> --compare <配对预测目录> --compare-lead0-preds <配对初值目录> --ismn --events --reports <输出目录>`。以 SMAP 作为第一组、双星作为第二组时，正的配对 MAE 差表示双星改善。也可用 `--factorial <JSON文件> --reports <输出目录>`，JSON 按实验 3 九个组名分别提供种子预测目录列表。


#### 复核后的评估与续跑约定

- `--test` 会复用同配置已保存的权重和基线系数，补齐缺失预测。存在隔离选模权重时同步生成 `preds_test_isolated_selected.zarr`。旧版 B3 没有保存回归器，缺失测试预测时仅重建该基线。新版同时保存 7 天和 10 天任务的 B3 权重。
- 实验 4 可用 `--e4-ages 7 --e4-modes fixed_old_12z_12_132h --e4-smap-lats 0 --e4-tracks adapted_retrain_primary` 单独运行一条曲线。默认 `--e4-family per-lead` 每个提前期覆盖 8 档，`--e4-family all-leads` 同时覆盖 10 个提前期共 80 项。两种口径独立落盘。曲线记录可评价样本 E、共同成功样本 J 和两组失败率，增益与上界按 J 计算。
- ISMN 和 SMAP L4 事件用各自的实测阈值，预测事件始终用 ERA5 同期阈值。逐日评分要求正负例各至少 10 个，事件机会表另计。格点切片要求每像元至少 30 个有效日且至少 50 个合格像元，配对增益以共同有效日判定。
- 站点配对先平均种子预测和对应初值。误差用第一组减第二组，相关、命中率、KGE 和 CSI 用第二组减第一组。距平净变化补充表为 `metrics_site_anom_delta.parquet` 和 `metrics_pixel_site_anom_delta.parquet`。站点 BH 校正按参照轨道、剖面、组对和指标分别跨提前期计算，格点探索性检验按四组组合与对比项跨提前期校正。确认性序列的 `p_fdr` 留空。
- `crps_approx` 保留两倍等权平均 Pinball，`crps_trapezoid` 按实际分位间隔积分，两端概率 0 和 1 的损失按零处理。
