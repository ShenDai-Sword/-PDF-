from __future__ import annotations

import json
import os
import subprocess
import sys
import re
from pathlib import Path
import yaml

def load_cfg() -> dict:
    cfg_path = Path("configs/project.yaml")
    if not cfg_path.exists(): return {}
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

def _emit_progress(pct: float, msg: str = ""):
    pct = float(max(0.0, min(100.0, pct)))
    print("@@PROGRESS@@" + json.dumps({"pct": pct, "msg": msg}, ensure_ascii=False), flush=True)

def _get_ffmpeg_path(cfg: dict) -> str:
    bin_path = cfg.get("paths", {}).get("ffmpeg_bin")
    if bin_path and Path(bin_path).exists(): return str(bin_path)
    return "ffmpeg"

def _get_duration_sec(ffmpeg_bin: str, input_file: str) -> float:
    ffprobe = ffmpeg_bin.replace("ffmpeg", "ffprobe")
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", input_file]
    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 0
        res = subprocess.check_output(cmd, startupinfo=startupinfo, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0).decode('utf-8').strip()
        return float(res)
    except Exception: return 0.0

def main():
    try:
        cfg = load_cfg()
        ffmpeg_bin = _get_ffmpeg_path(cfg)
        
        # 自动获取并验证输入路径配置
        input_path_str = cfg.get("paths", {}).get("audio_in", "")
        if not input_path_str:
            input_path_str = cfg.get("paths", {}).get("video_in", "")
            
        if not input_path_str:
            print("[Error] 缺少输入素材路径配置，请在操作界面指定有效的视频或音频文件。", file=sys.stderr)
            return 1
            
        input_path = Path(input_path_str).resolve()
        if not input_path.exists():
            print(f"[Error] 输入文件不存在: {input_path}", file=sys.stderr)
            return 1

        output_path = Path("inputs/audio.wav").resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        duration = _get_duration_sec(ffmpeg_bin, str(input_path))
        print(f"[Info] 开始音频预处理: {input_path.name} (预估时长: {duration:.2f}s)")

        cmd = [
            ffmpeg_bin, "-y", "-i", str(input_path),
            "-vn", "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le",
            "-progress", "pipe:1", str(output_path)
        ]

        startupinfo = None
        creationflags = 0
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 0
            creationflags = subprocess.CREATE_NO_WINDOW 

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True, startupinfo=startupinfo, creationflags=creationflags,
            encoding='utf-8', errors='ignore'
        )

        out_time_pattern = re.compile(r"out_time_us=(\d+)")

        while True:
            line = process.stdout.readline()
            if not line:
                if process.poll() is not None: break
                continue
            
            match = out_time_pattern.search(line)
            if match and duration > 0:
                us = int(match.group(1))
                current_sec = us / 1_000_000.0
                _emit_progress((current_sec / duration) * 100, "正在执行音频标准化处理...")

        if process.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            _emit_progress(100.0, "音频标准化处理完成")
            print(f"[Success] 音频文件已输出至: {output_path}")
            return 0
        else:
            print(f"[Error] 音频转码失败或输出文件无效，请检查 FFmpeg 状态及输入文件格式。", file=sys.stderr)
            return 1

    except Exception as e:
        print(f"[Error] 音频处理模块执行异常: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())