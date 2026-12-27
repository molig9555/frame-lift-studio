# AI 抠图 / 抠视频人物 —— 错误排查手册

适用链路：

```text
7860 主程序
  └─ /api/ai/matte/image 或 /api/ai/matte/video
       └─ 8191 抠图服务（matte_server.py）
            ├─ 图片：rembg + u2net.onnx
            └─ 视频：ffmpeg 抽帧 → RVM ONNX 逐帧抠像 → ProRes 4444 MOV + 绿幕 MP4
```

## 本次截图错误的结论

截图里的报错是：

```text
提交失败: <urlopen error [WinError 10061] 由于目标计算机积极拒绝，无法连接。>
```

它发生在「开始抠图」提交视频任务时，不是模型坏了，也不是 ffmpeg 坏了。

**直接原因：8191 抠图服务没有在监听。**

7860 只负责页面和转发；真正的抠图进程是独立的 `matte_server.py`，默认端口 8191。旧版主程序不会自动拉起它，所以只打开主程序、没运行 `启动本地出图服务.bat` 时，点「开始抠图」就会得到 10061。

**本次已处理：**

- 8191 已启动，`/health` 返回正常。
- 图片抠图实测成功：1024×1024，透明 PNG，首次加载模型约 47 秒。
- 视频抠图实测成功：2 秒测试片，48 帧，ProRes 4444 MOV + 绿幕 MP4。
- `ui_server.py` 已增加 8191 自愈：连接被拒绝时自动调用 `start_services.py` 拉起服务，再重试一次；仍失败时给出中文提示，不再直接抛英文 `urlopen error`。

## 常见错误总表

| 现象 / 报错 | 根因 | 处理 |
|---|---|---|
| `WinError 10061`、`目标计算机积极拒绝`、`Connection refused` | 8191 没启动，或端口被别的程序占用 | 双击 `启动本地出图服务.bat`；或运行 `python start_services.py --restart`；再查 `http://127.0.0.1:8191/health` |
| 新版提示「本地抠图服务未启动（8191 拒绝连接）」 | 自动拉起也失败，通常是依赖/模型/端口问题 | 看 `本地开源出图\matte_server.log` 和 `logs\抠图服务.log`；按下面条目继续排查 |
| `ffmpeg 不存在: ...\ffmpeg\ffmpeg.exe` | 发布包缺 `ffmpeg\ffmpeg.exe` | 从完整包恢复 `ffmpeg` 文件夹；图片抠图不依赖 ffmpeg，仍可用 |
| 找不到图片素材 / 找不到视频素材 | 素材 id 对应的文件被删除、改名，或换过一次上传目录 | 在页面重新上传，等素材卡片出现后再选它 |
| 日志出现 `[rvm] failed, fallback to u2net` | RVM 的 ONNX/CUDA 推理失败，自动退回逐帧 u2net | 任务仍可能完成，但会慢、帧间可能闪；把 `use_gpu` 设为 `false` 或恢复 RVM 权重后再跑 |
| 老版本报 URL 含中文/ASCII 编码错误 | 结果路径没有 URL 编码，Windows 中文路径触发 `urlopen` 编码异常 | 使用当前版本（结果 URL 已 `quote`）；仍报错就把发布包移到较短的英文路径 |
| `视频路径不合法（只接受工具工作目录内的文件）` | 素材被移动/删除，或传了工作目录外的路径 | 在页面重新上传；不要直接移动 `webui_work\uploads` 里的源文件 |
| `抽帧失败，详见 matte_server.log 中 [ffmpeg] 段` | 视频编码不支持、文件损坏、路径/权限异常、ffmpeg 解码失败 | 先用播放器确认能播；必要时转成 H.264/AAC 的 MP4 再上传；查看日志里的 ffmpeg 原始报错 |
| `没有抽到任何帧` | 视频时长为 0、抽帧参数异常、源文件不是有效视频 | 重新导出正常视频；确认时长 > 0；不要用只有封面没有视频流的文件 |
| `RVM 模型不存在: ...rvm_*.onnx` | `本地开源出图\models` 缺 RVM 权重 | 恢复 `rvm_resnet50_fp32.onnx` / `rvm_mobilenetv3_fp32.onnx`；或把 `matte_config.json` 的 `video_model` 改为 `u2net` |
| 图片抠图报模型下载/找不到 `u2net.onnx` | `models\u2net.onnx` 缺失，rembg 试图联网下载但网络不可用 | 恢复 `models\u2net.onnx`；不要依赖首次联网下载 |
| `No module named 'onnxruntime'` / `rembg` / `PIL` / `numpy` | 便携 Python 依赖不全 | 在发布包目录执行：`torch_interp\python\python.exe -m pip install onnxruntime rembg pillow numpy` |
| `CUDAExecutionProvider` 相关报错、cuDNN/cuBLAS 加载失败 | onnxruntime-gpu 与 CUDA DLL 不匹配 | 先把 `matte_config.json` 的 `use_gpu` 设为 `false` 用 CPU；图片会自动回退，视频会回退 u2net 路径 |
| `CUDA out of memory` / 显存不足 | 视频分辨率/帧率过高，或其他程序同时占显存 | 降低 `video_scale` / `video_fps`；先关掉其他占显存的程序；8GB 卡不要同时跑大视频抠像和别的重推理任务 |
| `合成失败，详见 matte_server.log 中 [ffmpeg] 段` | ProRes 编码失败、磁盘满、输出路径无权限 | 查磁盘剩余空间；降低 `video_scale`；确认 `webui_work\matte_out` 可写 |
| 任务一直 `processing` 不结束 | 视频太长、RVM 逐帧慢、ffmpeg 卡住、显存换页 | 看 `matte_server.log` 的 `[rvm]` / `[ffmpeg]` 进度；34 秒 1080p 视频可能需要数分钟，不要重复提交 |
| `unknown job` | 8191 服务重启后，内存里的任务表丢失 | 重新提交任务；这是异步任务只存内存的正常限制 |
| 页面一直转圈/超时 | 视频抽帧或 RVM 推理超过前端等待；或 8191 半死 | 查 8191 `/health` 和日志；重启 `start_services.py --restart` |
| 抠图结果边缘差、头发丢失 | u2net 对动漫线稿/半透明发丝本身有局限，不是服务错误 | 默认先用 u2net；追求二次元边缘可另装 `isnet-anime` 权重并把 `matte_config.json` 的 `model` 改过去；视频保持 RVM；复杂镜头做遮罩修补 |
| 视频有画面没声音 | 音轨回填失败，但不影响画面 | 查日志 `音轨回填失败`；用 AE/PR 手动对原音轨；MOV 仍可用 |

## 快速诊断命令

```powershell
# 1) 看抠图服务是否在监听
Get-NetTCPConnection -LocalPort 8191 -State Listen

# 2) 看抠图服务健康
Invoke-RestMethod http://127.0.0.1:8191/health

# 3) 看启动状态
& "..\torch_interp\python\python.exe" "start_services.py" --status

# 4) 看日志
Get-Content "matte_server.log" -Tail 50
Get-Content "logs\抠图服务.log" -Tail 50
```

## 性能与磁盘提醒（RTX 5060 8GB 实测）

- 图片：首次加载 u2net 约 47 秒，之后单张明显更快；页面提示已改为“首次 30–60 秒”，不要重复点击。
- 视频：测试片 2 秒、48 帧，从抽帧到 MOV + 绿幕 MP4 完成约 20 秒。
- 截图里的 `合成 1.1.mp4` 是 34.42 秒、1920×1080、60fps。按当前 `force_video=true`（24fps、1280 宽）大约会抽 826 帧，预计需要数分钟，ProRes 4444 输出可能达到 1GB 以上。开始前先确认 `D:` 盘剩余空间。
- 8GB 显存不要同时跑别的重推理任务和长视频抠像；先关掉其他占显存的程序再抠长视频更稳。

## 本次修改

- `ui_server.py`：`_matte_req` 增加 8191 连接失败自愈和中文错误提示；首次模型加载提示改为 30–60 秒。
- 本手册：`AI抠图_错误排查.md`。
