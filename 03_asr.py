from __future__ import annotations

import json
import os
import sys
import re
import wave
from pathlib import Path
from typing import Dict, Any, List
import yaml

dll_dir = Path("third_party/nvidia_dlls").resolve()
if dll_dir.exists():
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(dll_dir))
        except Exception:
            pass
    os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")

def load_cfg() -> dict:
    cfg_path = Path("configs/project.yaml")
    if not cfg_path.exists():
        return {}
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

def _emit_progress(pct: float, msg: str = ""):
    pct = float(max(0.0, min(100.0, pct)))
    payload = {"pct": pct, "msg": msg}
    print("@@PROGRESS@@" + json.dumps(payload, ensure_ascii=False), flush=True)

def get_source_fingerprint(cfg: dict) -> str:
    src_str = cfg.get("paths", {}).get("video_in", "")
    if not src_str:
        src_str = cfg.get("paths", {}).get("audio_in", "")
    if not src_str:
        return "no_source"
    
    src_path = Path(src_str)
    if not src_path.exists():
        return "source_missing"
        
    return f"{src_path.resolve()}_{src_path.stat().st_size}"

def test_cuda_health() -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        x = torch.randn(10, 10).cuda()
        y = torch.randn(10, 10).cuda()
        z = torch.matmul(x, y)
        torch.cuda.synchronize()
        return True
    except Exception as e:
        print(f"[Warning] CUDA initialization failed, downgrading to CPU: {e}", file=sys.stderr)
        return False

def get_audio_duration(audio_path: str) -> float:
    try:
        with wave.open(audio_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate)
    except Exception:
        return 1000.0

def main():
    cfg = load_cfg()
    paths = cfg.get("paths", {})
    audio_path = Path(paths.get("audio_wav", "inputs/audio.wav"))
    
    out_words = Path("work/asr/asr_words.json")
    out_segments = Path("work/asr/asr_segments.json")
    cache_marker = Path("work/asr/source_fingerprint.txt")
    out_words.parent.mkdir(parents=True, exist_ok=True)

    _emit_progress(1.0, "正在校验 ASR 缓存指纹...")
    
    current_fingerprint = get_source_fingerprint(cfg)
    if out_words.exists() and out_segments.exists() and cache_marker.exists():
        if cache_marker.read_text(encoding="utf-8").strip() == current_fingerprint:
            print("[Info] ASR 缓存指纹比对通过，直接沿用历史数据。")
            _emit_progress(100.0, "缓存数据加载完成")
            return 0

    if not audio_path.exists():
        print(f"[Error] 输入音频不存在: {audio_path}", file=sys.stderr)
        return 1

    _emit_progress(2.0, "初始化底层 ASR 引擎...")
    
    user_device = str(cfg.get("runtime", {}).get("device", "cuda")).lower()
    if user_device in ["cuda", "auto"] and test_cuda_health():
        device = "cuda"
        compute_type = "int8_float16" 
        print("[Info] 硬件加速(CUDA)已激活。")
    else:
        device = "cpu"
        compute_type = "int8"
        print("[Info] 运行在处理器(CPU)模式。")

    backend = str(cfg.get("asr", {}).get("backend", "whisper(medium)")).lower()
    duration_sec = get_audio_duration(str(audio_path))
    print(f"[Info] 选用 ASR 引擎: {backend.upper()} (音频时长: {duration_sec:.1f}s)")
    
    all_words: List[Dict[str, Any]] = []
    all_segs: List[Dict[str, Any]] = []

    if backend.startswith("whisper"):
        if "(" in backend and ")" in backend:
            model_size = backend.split("(")[1].split(")")[0].strip()
        else:
            model_size = str(cfg.get("asr", {}).get("whisper", {}).get("model", "medium"))
            
        _emit_progress(5.0, f"正在加载 Whisper 模型 ({model_size})...")
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as e:
            print(f"[Error] faster-whisper 加载崩溃: {e}", file=sys.stderr)
            return 1

        _emit_progress(15.0, "执行自回归逐字识别...")
        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500)
        )

        for seg in segments:
            all_segs.append({"start": seg.start, "end": seg.end, "text": seg.text})
            if seg.words:
                for w in seg.words:
                    all_words.append({"start": w.start, "end": w.end, "text": w.word, "probability": w.probability})
            pct = min(98.0, max(15.0, 15.0 + (seg.end / duration_sec) * 80.0))
            _emit_progress(pct, "处理音频时间戳中...")

    else:
        print(f"[Error] 未知的 ASR 引擎: {backend}", file=sys.stderr)
        return 1

    _emit_progress(99.0, "序列化输出并写入磁盘...")
    out_words.write_text(json.dumps(all_words, ensure_ascii=False, indent=2), encoding="utf-8")
    out_segments.write_text(json.dumps(all_segs, ensure_ascii=False, indent=2), encoding="utf-8")
    cache_marker.write_text(current_fingerprint, encoding="utf-8")

    _emit_progress(100.0, "ASR 任务流执行完毕")
    print(f"[Success] ASR 解析完成，总计提取 {len(all_words)} 个词元。")
    return 0

if __name__ == "__main__":
    sys.exit(main())