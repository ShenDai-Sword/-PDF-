from __future__ import annotations

import json
import re
import sys
import traceback
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml

def load_cfg() -> dict:
    cfg_path = Path("configs/project.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError("缺失配置文件: configs/project.yaml")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

def _emit_progress(done: float, total: float, msg: str = ""):
    pct = 0.0 if total <= 0 else float(done) / float(total) * 100.0
    payload = {"done": float(done), "total": float(total), "pct": float(pct), "msg": msg}
    print("@@PROGRESS@@" + json.dumps(payload, ensure_ascii=False), flush=True)

_keep_re = re.compile(r"[\u4e00-\u9fff0-9]+")

def norm_text(s: str) -> str:
    if not s: return ""
    s = unicodedata.normalize("NFKC", s)
    return "".join(_keep_re.findall(s))

def rect_to_poly(x0: float, y0: float, x1: float, y1: float) -> List[int]:
    x0i, y0i, x1i, y1i = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    return [x0i, y0i, x1i, y0i, x1i, y1i, x0i, y1i]

def filter_footnotes_by_height(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not lines or len(lines) < 3: 
        return lines
        
    all_ys = []
    for ln in lines:
        all_ys.extend(ln['bbox'][1::2])
    page_mid_y = min(all_ys) + (max(all_ys) - min(all_ys)) * 0.5
    
    death_y = float('inf')
    for ln in lines:
        text = ln.get('text', '').strip()
        ys = ln['bbox'][1::2]
        min_y = min(ys)
        
        if min_y > page_mid_y:
            if re.match(r'^[\(（\s]*([①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖㉗㉘㉙㉚]|\[\d{1,2}\]|\d{1,2}\s*[A-Z]\.)', text):
                if min_y < death_y:
                    death_y = min_y
                    
    valid_lines = []
    for ln in lines:
        if min(ln['bbox'][1::2]) >= death_y - 5:
            continue
        valid_lines.append(ln)
        
    return valid_lines

def sort_by_columns(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not lines: return []
    
    for ln in lines:
        xs = ln['bbox'][0::2]
        ys = ln['bbox'][1::2]
        ln['_cx'] = sum(xs) / 4.0
        ln['_min_y'] = min(ys)
        ln['_w'] = max(xs) - min(xs)
        
    lines.sort(key=lambda x: x['_cx'])
    
    columns = []
    current_col = [lines[0]]
    
    for i in range(1, len(lines)):
        gap = lines[i]['_cx'] - current_col[-1]['_cx']
        avg_w = (lines[i]['_w'] + current_col[-1]['_w']) / 2.0
        
        if gap > 150 or gap > avg_w * 1.5:  
            columns.append(current_col)
            current_col = [lines[i]]
        else:
            current_col.append(lines[i])
    columns.append(current_col)
    
    sorted_lines = []
    for col in columns:
        col.sort(key=lambda x: x['_min_y'])
        sorted_lines.extend(col)
        
    for ln in sorted_lines:
        ln.pop('_cx', None)
        ln.pop('_min_y', None)
        ln.pop('_w', None)
        
    return sorted_lines

def try_extract_pdf_text(pdf_path: Path, start_p: int, end_p: int, dpi: int = 350) -> Tuple[bool, List[Dict[str, Any]]]:
    try:
        import fitz
    except ImportError:
        print("[Warning] 依赖库 PyMuPDF 未安装，原生文字层解析不可用，将自动切换至 OCR 引擎。")
        return False, []

    zoom = float(dpi) / 72.0
    raw_pages: List[Dict[str, Any]] = []
    total_chars = 0
    pages_with_text = 0
    target_count = end_p - start_p + 1

    try:
        doc = fitz.open(str(pdf_path))
        for pn in range(start_p, end_p + 1):
            idx = pn - 1
            if idx < 0 or idx >= doc.page_count:
                print(f"[Warning] 目标页码 {pn} 超出 PDF 文档总页数 ({doc.page_count})，已跳过。")
                continue
            
            page = doc.load_page(idx)
            d = page.get_text("dict")
            lines_out: List[Dict[str, Any]] = []
            
            for blk in d.get("blocks", []) or []:
                if blk.get("type", 0) != 0: continue
                for ln in blk.get("lines", []) or []:
                    spans = ln.get("spans", []) or []
                    text = "".join((sp.get("text") or "") for sp in spans).strip()
                    if not text: continue
                    
                    xs0, ys0, xs1, ys1 = [], [], [], []
                    for sp in spans:
                        bb = sp.get("bbox")
                        if bb and len(bb) == 4:
                            xs0.append(float(bb[0])); ys0.append(float(bb[1]))
                            xs1.append(float(bb[2])); ys1.append(float(bb[3]))
                            
                    if xs0:
                        text_n = norm_text(text)
                        if text_n:
                            px0, py0 = min(xs0) * zoom, min(ys0) * zoom
                            px1, py1 = max(xs1) * zoom, max(ys1) * zoom
                            lines_out.append({
                                "text": text,
                                "text_norm": text_n,
                                "bbox": rect_to_poly(px0, py0, px1, py1),
                                "conf": 1.0
                            })
                            
            if lines_out:
                pages_with_text += 1
                total_chars += sum(len(x["text_norm"]) for x in lines_out)
                lines_out = filter_footnotes_by_height(lines_out)
                lines_out = sort_by_columns(lines_out)
                
            raw_pages.append({"page_no": pn, "lines": lines_out})
            _emit_progress(pn - start_p + 1, target_count, "正在解析原生文字层与坐标映射...")

        doc.close()
        
        if total_chars / max(1, target_count) < 20: 
            print(f"[Info] 目标页面平均字符数偏低，判定为扫描件，切换至 OCR 引擎。")
            return False, []
            
        print(f"[Success] 原生文字层解析成功，文本坐标映射完成。")
        return True, raw_pages

    except Exception as e:
        print(f"[Warning] PDF 文字层解析异常: {e}，将自动切换至 OCR 引擎。")
        return False, []

def run_paddle_ocr(start_p: int, end_p: int) -> List[Dict[str, Any]]:
    from paddleocr import PaddleOCR
    
    pages_dir = Path("work/pages")
    if not pages_dir.exists():
        raise FileNotFoundError(f"缺失渲染图像目录：{pages_dir}，请检查前置渲染模块是否正常执行。")

    print(f"[Info] 正在初始化 OCR 视觉引擎，准备处理区间: {start_p} - {end_p}...")
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="ch",
        det_model_dir=r"C:\paddleocr_models\whl\det\ch\ch_PP-OCRv4_det_infer",
        rec_model_dir=r"C:\paddleocr_models\whl\rec\ch\ch_PP-OCRv4_rec_infer",
        cls_model_dir=r"C:\paddleocr_models\whl\cls\ch_ppocr_mobile_v2.0_cls_infer"
    )

    raw_pages: List[Dict[str, Any]] = []
    target_count = end_p - start_p + 1
    processed = 0

    for pn in range(start_p, end_p + 1):
        img_path = pages_dir / f"{pn:04d}.png"
        if not img_path.exists():
            print(f"[Warning] 图像文件不存在: {img_path.name}，已跳过该页面的识别任务。")
            raw_pages.append({"page_no": pn, "lines": []})
            processed += 1
            continue

        res = ocr.ocr(str(img_path), cls=True)
        lines_out = []
        if res and res[0]:
            for item in res[0]:
                bbox_pts = item[0]
                text, conf = item[1][0], float(item[1][1])
                text_n = norm_text(text)
                
                if text_n and conf >= 0.40:
                    poly = []
                    for x, y in bbox_pts:
                        poly.extend([int(round(x)), int(round(y))])
                    lines_out.append({"bbox": poly, "text": text, "text_norm": text_n, "conf": conf})
        
        if lines_out:
            lines_out = filter_footnotes_by_height(lines_out)
            lines_out = sort_by_columns(lines_out)
            
        raw_pages.append({"page_no": pn, "lines": lines_out})
        processed += 1
        _emit_progress(processed, target_count, f"OCR 引擎处理中: {pn:04d}.png")
        
    print(f"[Success] OCR 图像识别任务执行完毕。")
    return raw_pages

def main():
    try:
        cfg = load_cfg()
        align_cfg = cfg.get("align", {})
        
        start_page = int(align_cfg.get("start_page", 0))
        end_page = int(align_cfg.get("end_page", 0))
        
        if start_page <= 0 or end_page <= 0 or end_page < start_page:
            raise RuntimeError(f"处理区间参数异常: start={start_page}, end={end_page}。请验证操作界面配置。")

        out_clean = Path("work/ocr/ocr_pages_clean.jsonl")
        pdf_path = Path(str(cfg.get("paths", {}).get("book_pdf", ""))).resolve()

        print(f"[Info] 文本提取任务范围锁定: {start_page} 至 {end_page}")

        is_pdf_ok = False
        result_pages = []
        if pdf_path.exists():
            dpi = 350
            try:
                meta = json.loads(Path("work/pages_meta.json").read_text(encoding="utf-8"))
                dpi = int(meta.get("dpi", 350))
            except Exception: pass
            
            is_pdf_ok, result_pages = try_extract_pdf_text(pdf_path, start_page, end_page, dpi)

        if not is_pdf_ok:
            print("[Info] 触发降级策略，启动视觉 OCR 引擎处理流...")
            result_pages = run_paddle_ocr(start_page, end_page)

        out_clean.parent.mkdir(parents=True, exist_ok=True)
        with out_clean.open("w", encoding="utf-8") as f:
            for p in result_pages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
                
        print(f"[Success] 页面文本数据提取完成，结果已序列化至: {out_clean.name}")
        return 0

    except Exception as e:
        print("[Error] 文本提取模块运行异常:", e, file=sys.stderr)
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    raise SystemExit(main())