# YOLO + VLM 实时视频分析系统

基于 **YOLOv8** 实时目标检测与 **Qwen2.5-VL** 视觉大模型（VLM）智能描述的 RTSP 视频流处理程序。支持本地显示、FFmpeg 推流、自动保存检测视频片段，并可定时或手动触发大模型对画面进行语义描述。

## 📌 主要功能

- **实时目标检测**：使用 YOLOv8 对 RTSP 视频流进行检测，并绘制边界框和类别标签。
- **视觉大模型描述**：集成 SiliconFlow 提供的 Qwen2.5-VL 多模态模型，自动（或手动）分析画面内容，输出场景、物体、活动等文本描述。
- **RTSP 推流**：将处理后的视频（带标注框和 FPS）重新推送到另一个 RTSP 地址，供其他客户端播放。
- **本地实时显示**：可选本地窗口实时预览，支持键盘控制（`Q` 退出，`C` 手动触发大模型分析）。
- **自动保存检测视频**：按设定的时长（默认 10 秒）自动分割保存检测结果为 MP4 文件，便于回放和归档。
- **高性能设计**：YOLO 检测采用优化的推理参数；VLM 请求使用线程池异步处理，不阻塞视频流。

## 🖥️ 系统架构

RTSP 输入 → YOLO 检测 → 绘制结果 → 保存视频片段 + 推流输出
                     ↘ 定时/手动 → VLM 异步分析 → 控制台输出描述

## 📦 环境要求

- **操作系统**：Linux / Windows / macOS
- **Python**：3.8 或更高版本
- **依赖库**：见 `requirements.txt`
- **FFmpeg**：用于 RTSP 推流（需确保 `ffmpeg` 命令可用）
- **硬件**：建议至少 4GB 内存，CPU 可运行 YOLOv8n（如需更快速率可启用 CUDA）

## 🔧 安装与配置

### 1. 克隆或下载代码

```
git clone https://github.com/your-repo/yolo-vlm-rtsp.git
cd yolo-vlm-rtsp
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容示例：

```
ultralytics>=8.0.0
opencv-python
requests
numpy
```

### 3. 安装 FFmpeg

- **Ubuntu/Debian**：`sudo apt install ffmpeg`
- **Windows**：下载 [FFmpeg](https://ffmpeg.org/download.html) 并添加到 PATH
- **macOS**：`brew install ffmpeg`

### 4. 配置 API 密钥（视觉大模型）

本程序使用 **SiliconFlow** 提供的 Qwen2.5-VL 模型服务。请先注册获取 API Key，然后**直接修改代码中的 `VLM_API_KEY` 变量**：

编辑 `yolo_plus_vlm_optimized.py`，找到：

```python
VLM_API_KEY = "your-siliconflow-api-key-here"   # 请替换为真实Key
```

### 5. 准备 YOLO 模型权重

程序默认使用 `yolov8n.pt`，首次运行时会自动从 Ultralytics 下载。也可手动下载其他模型（如 yolov8s.pt）并修改 `YOLO_MODEL_PATH` 配置。

## 🚀 使用方法

### 修改视频流地址

编辑 `yolo_plus_vlm_optimized.py` 开头的配置：

```python
RTSP_INPUT = "rtsp://127.0.0.1:25544/input"   # 输入流地址
RTSP_OUTPUT = "rtsp://127.0.0.1:25544/output" # 推流输出地址
```

确保输入 RTSP 源可访问，输出地址可被 RTSP 服务器接收（例如使用 Mediamtx 或 Live555）。

### 运行程序

```bash
python yolo_plus_vlm_optimized.py
```

程序启动后将：
- 连接输入 RTSP 流
- 启动 FFmpeg 推流进程
- 显示实时检测窗口（可关闭）
- 自动保存检测视频片段到 `./detection_videos/` 目录
- 每 30 帧（或按 `C` 键）触发一次大模型分析，结果打印在控制台

### 键盘控制

- **Q**：退出程序
- **C**：手动触发一次 VLM 分析（对当前画面进行描述）

## ⚙️ 配置参数说明

所有配置集中在代码文件开头的“通用配置”和“视觉大模型配置”区域，可根据需要修改。

| 参数                    | 说明                     | 默认值                          |
| ----------------------- | ------------------------ | ------------------------------- |
| `RTSP_INPUT`            | 输入 RTSP 流地址         | `rtsp://127.0.0.1:25544/input`  |
| `RTSP_OUTPUT`           | 输出 RTSP 推流地址       | `rtsp://127.0.0.1:25544/output` |
| `YOLO_MODEL_PATH`       | YOLO 模型路径            | `yolov8n.pt`                    |
| `YOLO_CONF_THRESHOLD`   | 检测置信度阈值           | `0.5`                           |
| `YOLO_DEVICE`           | 推理设备（cpu/cuda）     | `cpu`                           |
| `SHOW_LOCAL_WINDOW`     | 是否显示本地预览窗口     | `True`                          |
| `SHOW_FPS`              | 是否在画面上显示 FPS     | `True`                          |
| `FFMPEG_PRESET`         | FFmpeg 编码预设（速度）  | `ultrafast`                     |
| `FFMPEG_CRF`            | 视频质量（越小质量越高） | `28`                            |
| `SAVE_DETECTION_VIDEO`  | 是否保存检测视频         | `True`                          |
| `SAVE_DURATION_SECONDS` | 单个视频片段时长（秒）   | `10`                            |
| `SAVE_VIDEO_PATH`       | 保存路径                 | `./detection_videos/`           |
| `VLM_ENABLED`           | 是否启用大模型           | `True`                          |
| `VLM_API_KEY`           | SiliconFlow API Key      | 需自行填写                      |
| `VLM_MODEL`             | 模型名称                 | `Qwen/Qwen2.5-VL-7B-Instruct`   |
| `SAMPLE_INTERVAL`       | 自动分析间隔（帧数）     | `30`                            |
| `MANUAL_TRIGGER_KEY`    | 手动触发键（ASCII码）    | `ord('c')`                      |

## 📁 输出文件

- **检测视频片段**：保存在 `SAVE_VIDEO_PATH` 目录下，文件名格式 `detection_YYYYMMDD_HHMMSS.mp4`，每个片段时长由 `SAVE_DURATION_SECONDS` 决定。
- **控制台输出**：VLM 分析结果会实时打印，例如：
  
  ![001](./img/001.png)

## ❓ 常见问题

### 1. 无法打开 RTSP 流

- 确保 RTSP 源地址正确，且网络可达。
- 尝试将 `rtsp_transport` 改为 `udp`（代码中默认为 `tcp`），或使用 `VLC` 验证流是否正常。

### 2. FFmpeg 推流失败

- 检查 FFmpeg 是否已安装并在 PATH 中。
- 确认输出 RTSP 地址对应的服务器（如 Mediamtx）已启动并允许推送。

### 3. VLM 调用返回 403 错误

- API Key 无效或模型名称错误，请检查 SiliconFlow 账户余额及模型权限。
- 确保 `VLM_MODEL` 设置为正确的多模态模型。

### 4. 保存视频片段失败

- 检查 `SAVE_VIDEO_PATH` 目录是否有写入权限。
- 如果磁盘空间不足，程序会自动禁用保存功能并输出错误提示。

### 5. 程序运行卡顿或延迟高

- 降低 YOLO 输入尺寸 `YOLO_IMGSZ`（如 320）。
- 使用 GPU 加速：设置 `YOLO_DEVICE = "cuda"`。
- 减少 VLM 自动分析频率：增大 `SAMPLE_INTERVAL`。

## 📄 许可证

本项目仅供学习研究使用。YOLOv8 遵循 GPL-3.0 许可证；Qwen2.5-VL 模型的使用请参考其各自许可证。
