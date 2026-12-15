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
