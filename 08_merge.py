from __future__ import annotations
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
import yaml
import concurrent.futures
from PIL import Image, ImageDraw

def load_cfg():
    """加载项目配置文件"""
    p = Path("configs/project.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}

def _emit_progress(pct: float, msg: str = ""):
    """向主进程发送进度更新信号"""
    print("@@PROGRESS@@" + json.dumps({"pct": float(pct), "msg": msg}, ensure_ascii=False), flush=True)

progress_lock = threading.Lock()
global_frames_done = 0
total_frames = 1

def run_chunk_in_memory(chunk: dict, plan: dict, audio_path: str, ffmpeg: str, out_dir: Path):
    """在内存中渲染单个视频分块并调用FFmpeg进行编码"""
    global global_frames_done
    
    cfg = load_cfg()
    # 读取配置文件中的设备选项 (cuda / cpu / auto)
    device = str(cfg.get("runtime", {}).get("device", "auto")).lower()
    
    W, H = plan["resolution"]
    FPS = plan["fps"]
    chunk_dur = chunk["end"] - chunk["start"]
    out_ts = out_dir / f"chunk_{chunk['index']:03d}.ts"
    
    # 预加载当前分块所需的页面图像
    page_cache = {}
    for seg in chunk["segments"]:
        pno = str(seg["page"])
        if pno not in page_cache:
            img_path = plan["page_geo"][pno]["img"]
            nw, nh = plan["page_geo"][pno]["nw"], plan["page_geo"][pno]["nh"]
            img = Image.open(img_path).convert("RGBA")
            if img.size != (nw, nh):
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
            page_cache[pno] = img

    # 自动检测当前系统是否支持 NVIDIA 硬件加速编码
    if device == "auto":
        try:
            subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            device = "cuda"
        except Exception:
            device = "cpu"

    # 根据设备类型配置视频编码器
    if device == "cuda":
        encoder_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "5M"]
    else:
        encoder_args = ["-c:v", "libx264", "-preset", "fast", "-b:v", "5M"]

    # 构建 FFmpeg 命令行参数
    cmd = [
        ffmpeg, "-y", "-hide_banner",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",  
        "-ss", str(chunk["start"]), "-t", str(chunk_dur), "-i", str(audio_path),
        "-map", "0:v", "-map", "1:a",
        # 调整视频分辨率，确保宽度和高度均为偶数，以兼容 H.264 编码标准
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p", 
    ] + encoder_args + [
        "-c:a", "aac", "-b:a", "192k",
        str(out_ts)
    ]
    
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)

    current_time = chunk["start"]
    frame_dur = 1.0 / FPS
    seg_idx = 0
    segs = chunk["segments"]
    
    frame_count = int(chunk_dur * FPS)
    last_pno = None 
    
    # 初始化帧缓存状态，用于优化静态阅读区间的渲染性能
    last_cache_key = None
    last_cached_bytes = None
    
    try:
        for _ in range(frame_count):
            while seg_idx < len(segs) - 1 and current_time >= segs[seg_idx+1]["start"] - 0.001:
                seg_idx += 1
            seg = segs[seg_idx]
            
            pno = str(seg["page"])
            
            if pno != last_pno:
                img = page_cache[pno]
                geo = plan["page_geo"][pno]
                last_pno = pno
            
            crop_x = geo["crop_x"]
            t = current_time - seg["start"]
            dur = max(0.001, seg["end"] - seg["start"])
            
            # 计算当前帧的Y轴滚动位置
            if dur < 0.2 or seg["y1"] == seg["y0"]:
                cy = seg["y1"]
            else:
                p = max(0.0, min(1.0, t / dur))
                cy = seg["y0"] + (seg["y1"] - seg["y0"]) * (p * p * (3 - 2 * p))
            
            cy = int(cy)
            
            # 构建当前帧的状态签名
            rect_signature = tuple(seg["rect_s"]) if seg.get("rect_s") else None
            current_cache_key = (pno, cy, rect_signature)
            
            if current_cache_key == last_cache_key and last_cached_bytes is not None:
                # 缓存命中：当前帧与上一帧状态一致，直接复用已渲染的字节流数据
                frame_bytes = last_cached_bytes
            else:
                # 缓存未命中：当前帧状态发生变化（如滚动、翻页或高亮更新），执行重绘操作
                frame = img.crop((crop_x, cy, crop_x + W, cy + H)).convert("RGB")
                
                # 绘制文本高亮区域
                if rect_signature:
                    rx, ry, rx2, ry2 = rect_signature
                    fx1, fy1 = rx - crop_x, ry - cy
                    fx2, fy2 = rx2 - crop_x, ry2 - cy
                    bw, bh = int(fx2 - fx1), int(fy2 - fy1)
                    
                    if bw > 0 and bh > 0:
                        new_fy1 = fy1 + int(bh * 0.10)
                        new_bh = int(bh * 0.90)
                        
                        if new_bh > 0:
                            grey_box = Image.new('RGBA', (bw, new_bh), (128, 128, 128, 25))
                            frame.paste(grey_box, (int(fx1), int(new_fy1)), mask=grey_box)
                
                frame_bytes = frame.tobytes()
                # 更新缓存状态
                last_cache_key = current_cache_key
                last_cached_bytes = frame_bytes
            
            # 将渲染完成的图像字节流写入 FFmpeg 进程
            proc.stdin.write(frame_bytes)
            current_time += frame_dur
            
            with progress_lock:
                global_frames_done += 1
                if global_frames_done % 20 == 0:
                    pct = 5.0 + (global_frames_done / total_frames) * 85.0
                    _emit_progress(pct, f"正在执行图像渲染 (当前帧: {global_frames_done}/{total_frames})...")

    except Exception as e:
        proc.stdin.close()
        proc.terminate()
        raise e
        
    proc.stdin.close()
    proc.wait()
    return out_ts

def main():
    """合并脚本主执行入口"""
    global total_frames
    cfg = load_cfg()
    audio_path = Path(cfg.get("paths", {}).get("audio_wav", "inputs/audio.wav"))
    plan_path = Path("work/ffmpeg/render_plan.json")
    out_dir = Path("work/ffmpeg")
    final_out = Path(cfg.get("paths", {}).get("final_video", "outputs/final.mp4"))
    
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    chunks = plan["chunks"]
    total_frames = sum(int((c["end"] - c["start"]) * plan["fps"]) for c in chunks)
    ts_files = []
    
    _emit_progress(2.0, "正在启动内存级帧服务引擎 (Frame Server)...")
    
    # 采用线程池并发处理视频分块
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        ffmpeg_bin_path = cfg.get("paths", {}).get("ffmpeg_bin", "ffmpeg")
        futures = {executor.submit(run_chunk_in_memory, c, plan, str(audio_path), ffmpeg_bin_path, out_dir): c for c in chunks}
        for f in concurrent.futures.as_completed(futures):
            try:
                ts_files.append(f.result())
            except Exception as e:
                print(f"[Error] 视频渲染核心组件异常: {e}", file=sys.stderr)
                return 1

    # 按照分块顺序进行排序，准备最终合并
    ts_files.sort(key=lambda p: p.name)
    list_file = out_dir / "concat_list.txt"
    list_file.write_text("\n".join([f"file '{p.resolve().as_posix()}'" for p in ts_files]), encoding="utf-8")

    _emit_progress(92.0, "正在封装合并视频分块数据流...")
    
    # 组合所有分块生成最终的 MP4 视频文件
    concat_cmd = [
        cfg.get("paths", {}).get("ffmpeg_bin", "ffmpeg"), "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file.resolve()), "-c", "copy", str(final_out.resolve())
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)

    _emit_progress(100.0, "视频渲染与封装任务已成功完成")
    return 0

if __name__ == "__main__":
    sys.exit(main())