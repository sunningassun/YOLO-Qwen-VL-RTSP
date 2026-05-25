"""
yolo_plus_vlm_optimized.py
集成YOLO实时检测 + Qwen2.5-VL视觉大模型描述的RTSP视频处理程序（优化版）
"""

import cv2
import subprocess
import threading
import time
import base64
import requests
import os
import sys
from ultralytics import YOLO
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

# ====================== 通用配置 ======================
RTSP_INPUT = "rtsp://127.0.0.1:25544/input"
RTSP_OUTPUT = "rtsp://127.0.0.1:25544/output"

# YOLO参数
YOLO_MODEL_PATH = "yolov8n.pt"
YOLO_CONF_THRESHOLD = 0.5
YOLO_IOU_THRESHOLD = 0.45
YOLO_DEVICE = "cpu"          # 若有CUDA可改为 "cuda"
YOLO_IMGSZ = 640
YOLO_VERBOSE = False

# 显示与推流
SHOW_LOCAL_WINDOW = True
SHOW_FPS = True
FFMPEG_PRESET = "ultrafast"
FFMPEG_CRF = 28

# 保存检测视频
SAVE_DETECTION_VIDEO = True
SAVE_DURATION_SECONDS = 10          # 单个视频片段时长
SAVE_VIDEO_PATH = "./detection_videos/"

# ==================== 视觉大模型配置 ====================
VLM_ENABLED = True
# 直接在此处填写你的API Key（注意：不要将此代码上传到公开仓库）
VLM_API_KEY = "your-siliconflow-api-key-here"   # 请替换为真实Key
VLM_BASE_URL = "https://api.siliconflow.cn/v1"
VLM_MODEL = "Qwen/Qwen3.5-35B-A3B"      # 多模态视觉模型
VLM_TEMPERATURE = 0.7
VLM_MAX_TOKENS = 512
SAMPLE_INTERVAL = 30                     # 每30帧自动调用一次
MANUAL_TRIGGER_KEY = ord('c')
VLM_MAX_RETRIES = 2                      # 调用失败时重试次数

# 检查API Key是否填写
if VLM_ENABLED and (VLM_API_KEY == "your-siliconflow-api-key-here" or not VLM_API_KEY):
    print("⚠️ 请先在代码中填写正确的 SILICONFLOW_API_KEY")
    VLM_ENABLED = False

# ==================== 多线程控制 ====================
VLM_EXECUTOR = ThreadPoolExecutor(max_workers=3)   # 限制并发大模型请求数量

# =======================================================

def print_ffmpeg_log(process):
    """打印FFmpeg日志"""
    for line in iter(process.stderr.readline, b''):
        if line:
            print(f"[FFmpeg] {line.decode('utf-8', errors='ignore').strip()}")

def create_save_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"✅ 创建保存目录: {path}")

# ============== 视觉大模型调用函数（带重试） ==============
def encode_frame_to_base64(frame):
    """将OpenCV帧编码为JPEG并转为base64"""
    ret, buffer = cv2.imencode('.jpg', frame)
    if not ret:
        return None
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{jpg_as_text}"

def call_visual_language_model(frame, question="请用中文简要描述这张图片中的场景、物体和活动。"):
    """
    发送帧到视觉大模型，返回描述文本（支持自动重试）。
    """
    if not VLM_ENABLED or VLM_API_KEY is None:
        return "[VLM未启用]"

    image_data = encode_frame_to_base64(frame)
    if image_data is None:
        return "[编码帧失败]"

    headers = {
        "Authorization": f"Bearer {VLM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": VLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_data}}
                ]
            }
        ],
        "temperature": VLM_TEMPERATURE,
        "max_tokens": VLM_MAX_TOKENS
    }

    for attempt in range(VLM_MAX_RETRIES + 1):
        try:
            response = requests.post(
                f"{VLM_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            elif response.status_code == 403:
                return "[API错误 403：请检查API Key或模型权限]"
            else:
                print(f"[VLM] 第{attempt+1}次请求失败，状态码: {response.status_code}")
        except Exception as e:
            print(f"[VLM] 第{attempt+1}次请求异常: {e}")
        if attempt < VLM_MAX_RETRIES:
            time.sleep(1)  # 等待1秒后重试
    return "[VLM调用失败，已达最大重试次数]"

# ==================== 主函数 ====================
def main():
    # 创建保存目录（如果需要）
    save_enabled = SAVE_DETECTION_VIDEO  # 转为局部可修改标志
    if save_enabled:
        create_save_directory(SAVE_VIDEO_PATH)

    # 加载YOLO模型
    print(f"🚀 加载YOLO模型: {YOLO_MODEL_PATH}")
    model = YOLO(YOLO_MODEL_PATH)

    # 强制RTSP使用TCP传输（提高稳定性，避免画面模糊）
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

    # 打开输入流
    cap = cv2.VideoCapture(RTSP_INPUT)
    if not cap.isOpened():
        print(f"❌ 无法打开输入流: {RTSP_INPUT}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"✅ 视频流: {width}x{height} @ {fps:.1f} FPS (传输: TCP)")

    # 视频保存相关变量
    video_writer = None
    save_frame_count = 0
    total_save_frames = int(fps * SAVE_DURATION_SECONDS) if fps > 0 else 300
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    current_save_filename = ""

    if save_enabled:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        current_save_filename = f"{SAVE_VIDEO_PATH}detection_{timestamp}.mp4"
        video_writer = cv2.VideoWriter(current_save_filename, fourcc, fps, (width, height))
        if not video_writer.isOpened():
            print("❌ 无法创建视频文件，关闭保存功能")
            save_enabled = False
            video_writer = None
        else:
            print(f"🎥 开始保存视频至: {current_save_filename} ({SAVE_DURATION_SECONDS}秒)")

    # FFmpeg推流命令
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", FFMPEG_PRESET,
        "-crf", str(FFMPEG_CRF),
        "-f", "rtsp",
        RTSP_OUTPUT
    ]
    print(f"🚀 启动FFmpeg推流至: {RTSP_OUTPUT}")
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    threading.Thread(target=print_ffmpeg_log, args=(process,), daemon=True).start()

    # 统计
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    frame_index = 0

    print("\n🎬 开始实时处理（Q键退出，C键手动触发大模型分析）")
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("⚠️ 视频流中断，尝试重连...")
                time.sleep(1)
                cap.release()
                cap = cv2.VideoCapture(RTSP_INPUT)
                continue

            # YOLO检测
            results = model(frame, conf=YOLO_CONF_THRESHOLD, iou=YOLO_IOU_THRESHOLD,
                            device=YOLO_DEVICE, imgsz=YOLO_IMGSZ, verbose=YOLO_VERBOSE)
            annotated_frame = results[0].plot(line_width=2)

            # FPS显示
            if SHOW_FPS:
                fps_counter += 1
                if time.time() - fps_start_time >= 1:
                    current_fps = fps_counter / (time.time() - fps_start_time)
                    fps_counter = 0
                    fps_start_time = time.time()
                cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)

            # 保存视频（按片段时长控制）
            if save_enabled and video_writer:
                video_writer.write(annotated_frame)
                save_frame_count += 1
                if save_frame_count >= total_save_frames:
                    # 达到时长，关闭当前文件，准备保存新片段
                    video_writer.release()
                    print(f"✅ 视频片段保存完成: {current_save_filename}")
                    # 创建下一个片段文件
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    current_save_filename = f"{SAVE_VIDEO_PATH}detection_{timestamp}.mp4"
                    video_writer = cv2.VideoWriter(current_save_filename, fourcc, fps, (width, height))
                    save_frame_count = 0
                    if not video_writer.isOpened():
                        print("❌ 无法创建新视频文件，停止保存")
                        save_enabled = False
                        video_writer = None

            # 视觉大模型采样（异步提交到线程池）
            if VLM_ENABLED and (frame_index % SAMPLE_INTERVAL == 0) and frame_index != 0:
                VLM_EXECUTOR.submit(lambda f=annotated_frame.copy(): print(f"\n[VLM描述] {call_visual_language_model(f)}\n"))

            # 本地显示与按键控制
            if SHOW_LOCAL_WINDOW:
                cv2.imshow("YOLO + VLM", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == MANUAL_TRIGGER_KEY:
                    print("🟢 手动触发大模型分析...")
                    VLM_EXECUTOR.submit(lambda f=annotated_frame.copy(): print(f"\n[VLM描述] {call_visual_language_model(f)}\n"))

            # 推流
            try:
                process.stdin.write(annotated_frame.tobytes())
            except BrokenPipeError:
                print("❌ FFmpeg进程已关闭")
                break

            frame_index += 1

    except KeyboardInterrupt:
        pass
    finally:
        # 清理资源
        print("\n🛑 正在退出...")
        cap.release()
        cv2.destroyAllWindows()
        if process.poll() is None:
            process.stdin.close()
            process.wait()
        if video_writer:
            video_writer.release()
        VLM_EXECUTOR.shutdown(wait=False)
        print("✅ 程序退出")

if __name__ == "__main__":
    main()