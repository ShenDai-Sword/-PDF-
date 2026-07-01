from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from PIL import Image
import yaml

def load_cfg():
    p = Path("configs/project.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}

def _emit_progress(pct: float, msg: str = ""):
    print("@@PROGRESS@@" + json.dumps({"pct": float(pct), "msg": msg}, ensure_ascii=False), flush=True)

def calc_geo(pno: int, W: int, H: int) -> dict:
    img = Path(f"work/pages/{pno:04d}.png")
    with Image.open(img) as im:
        iw, ih = im.size
    scale = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    crop_x = (nw - W) // 2
    return {"img": str(img.resolve()), "nw": nw, "nh": nh, "crop_x": crop_x, "sx": scale, "sy": scale}

def main():
    try:
        cfg = load_cfg()
        W = int(cfg.get("video", {}).get("width", 1920))
        H = int(cfg.get("video", {}).get("height", 1080))
        
        tl_path = Path("work/asr/timeline_render.json")
        timeline = json.loads(tl_path.read_text(encoding="utf-8"))
            
        pages_needed = sorted({int(s["page"]) for s in timeline})
        page_geo = {p: calc_geo(p, W, H) for p in pages_needed}
        
        start_page = cfg.get("align", {}).get("start_page", pages_needed[0])
        start_ratio = float(cfg.get("video", {}).get("manual_start_box_ratio", 0.0))
        last_y_map = {p: int(start_ratio * max(0, page_geo[p]["nh"] - H)) if p == start_page else 0 for p in pages_needed}
        
        # 计算全局画面的 Y 轴平滑运动轨迹参数
        for s in timeline:
            pno = int(s["page"])
            geo = page_geo[pno]
            lim_y = max(0, geo["nh"] - H)
            target_y = H * 0.38
            
            if s.get("bbox"):
                b = s["bbox"]
                if len(b) == 4:
                    s["rect_s"] = [b[0]*geo["sx"], b[1]*geo["sy"], b[2]*geo["sx"], b[3]*geo["sy"]]
                    y_center = (b[1] + b[3]) / 2.0 * geo["sy"]
                else:
                    s["rect_s"] = [b[0]*geo["sx"], b[1]*geo["sy"], b[4]*geo["sx"], b[5]*geo["sy"]]
                    y_center = (b[1] + b[5]) / 2.0 * geo["sy"]
                y_des = int(y_center - target_y)
            else:
                y_des = last_y_map.get(pno, 0)
            
            y_des = max(0, min(lim_y, y_des))
            s["y0"] = last_y_map.get(pno, 0)
            if y_des < s["y0"]: y_des = s["y0"]
            s["y1"] = y_des
            last_y_map[pno] = y_des

        # 按照 300 秒 (5分钟) 阈值进行视频任务分块切割
        chunks, curr_chunk, curr_dur = [], [], 0
        for s in timeline:
            curr_chunk.append(s)
            curr_dur += (s["end"] - s["start"])
            if curr_dur >= 300:
                chunks.append(curr_chunk); curr_chunk = []; curr_dur = 0
        if curr_chunk: chunks.append(curr_chunk)

        render_plan = {
            "resolution": [W, H],
            "fps": int(cfg.get("video", {}).get("fps", 30)),
            "page_geo": page_geo,
            "chunks": [{"index": i, "start": c[0]["start"], "end": c[-1]["end"], "segments": c} for i, c in enumerate(chunks)]
        }

        out_dir = Path("work/ffmpeg")
        out_dir.mkdir(parents=True, exist_ok=True)
        Path("work/ffmpeg/render_plan.json").write_text(json.dumps(render_plan, ensure_ascii=False, indent=2), encoding="utf-8")
        
        _emit_progress(100.0, "图像渲染轨迹与分块计划计算完成")
        return 0

    except Exception as e:
        print(f"[Error] 渲染计划计算模块异常: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())