# FrameLift Studio

本地运行的视频增强与媒体处理工作台（Windows 桌面应用，Python 实现）。

程序默认只监听 `127.0.0.1:7860`，素材和成片默认留在本机。

## 功能

| 能力 | 说明 |
| --- | --- |
| 超分 | Real-ESRGAN / Real-CUGAN |
| 补帧 | RIFE、GMFSS Fortuna / union、EMA-VFI、FILM / SoftSplat-Lite |
| AI 抠图 | 图片去背景、视频人物抠像（MatAnyone2 + SAM point） |
| 媒体工具 | 格式转换、提取音频、人声分离 |
| 云端渲染 | 本机导出任务包，交给 OpenI A100 或租用 4090 出片 |

## 本仓库包含什么

**源码与文档**（本仓库）：

- 打包好的桌面程序 `FrameLift Studio.exe`（免 Python 环境，双击即用）
- 主服务 `ui_server.py` + 内置界面 `ui.html`
- 任务编排 `fl_pro.py` / `fl_dag.py` / `fl_graph.py`（DAG 图执行）
- 人声/伴奏分离 `media_sep.py`（Roformer）、`media_sep_roformer.py`
- 云端引擎 `cloud_engine_src.py`（任务包导出与回传）
- 抠图服务 `本地开源出图/`（matte_server / matanyone2_matte / sam_point）
- 权重按需补齐 `weights_fetch.py`（从 Release 附件下载，带 Ed25519 签名校验）
- 增量更新 `update_sync.py` + `update_manifest.json` 签名体系
- 启动器 `start_all.py` / `webui_entry.py` / `desktop_launcher.py` / `启动 FrameLift Studio.vbs`
- 使用说明 `使用说明与注意事项.md`、排错手册 `AI抠图_错误排查.md`、
  发布说明 `发布新版本说明.md` / `更新公告.md` / `旧包更新公告.md`、教程 `教程/`
- 自解压工具 `tools/7z/`
- 开源协议 `LICENSE`（MIT）、源码依赖清单 `requirements.txt`

**不在本仓库**（体积原因，需随发布包获取）：

| 路径 | 内容 | 获取方式 |
| --- | --- | --- |
| `models/` | 各类模型权重（~2GB） | 发布包自带 / `weights_fetch.py` 补齐 |
| `torch_interp/` | 便携 Python + PyTorch 运行时（~6GB） | 发布包自带 |
| `rife/` `esrgan/` `esrgan_cugan/` | ncnn-vulkan 可执行文件 + 权重 | 发布包自带 |
| `ffmpeg/` | ffmpeg / ffprobe | 发布包自带 |
| `webui_work/` | 运行时工作目录（输出、日志） | 自动生成 |
| `_vendor/` | 内置 Pillow 副本 | 可用 pip 安装的 Pillow 替代 |

## 运行

**免安装方式**：直接双击 `FrameLift Studio.exe`（内置运行时，无需 Python 环境）。

源码方式：

```bat
一键启动全部服务.bat
```

或：

```
python start_all.py            :: 启动 7860 主服务 + 8191 抠图服务，就绪后打开页面
python start_all.py --status   :: 只检查端口
```

分发场景：整包解压后运行 `创建桌面快捷方式.bat` 在桌面生成快捷方式（不写注册表）。

## 依赖

源码方式运行：`pip install -r requirements.txt`（Pillow / numpy / opencv-python / onnxruntime）。

- Python 3（发布包内置便携版 `torch_interp/python`）
- PyTorch（补帧/分离模型，随便携运行时提供）
- ffmpeg（媒体转封装）
- Pillow（发布包内置 `_vendor`，独立运行时可 `pip install pillow`）

## 目录速览

```
fl_pro.py          主流程（档位/队列/云端任务编排）
fl_dag.py          DAG 任务图
fl_graph.py        图节点定义
ui_server.py      7860 本地服务（静态页 + JSON API）
ui.html            工作台界面（单文件，内置于 ui_server）
cloud_engine_src.py 云端渲染引擎源码
media_sep.py       人声分离（Roformer）
本地开源出图/      AI 抠图子服务（8191）
weights_fetch.py   权重补齐 + 签名校验
update_sync.py     增量更新同步
start_all.py       一键启动
tools/签名更新清单.py  更新清单 Ed25519 签名工具
发布更新.py        发布流程入口
```

## 安全说明

- 更新清单与权重清单使用 Ed25519 签名（`D:\FrameLift_secret\update_signing.key`，私钥不入库），验签失败拒绝执行/下载。
- 云端 Cookie 等凭据仅存本机，不进入代码库。
