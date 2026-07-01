from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
import fitz  # PyMuPDF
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

def main():
    try:
        cfg = load_cfg()
        paths = cfg.get("paths", {})
        align_cfg = cfg.get("align", {})
        
        # 1. 确定渲染区间
        start_page = int(align_cfg.get("start_page", 0))
        end_page = int(align_cfg.get("end_page", 0))
        
        if start_page <= 0 or end_page <= 0 or end_page < start_page:
            raise RuntimeError(f"页面区间配置无效: {start_page} -> {end_page}。请在操作界面中检查首尾页设置。")

        pdf_path = Path(str(paths.get("book_pdf", ""))).resolve()
        out_dir = Path("work/pages")
        meta_path = Path("work/pages_meta.json")

        if not pdf_path.exists():
            raise FileNotFoundError(f"未找到指定的 PDF 文档: {pdf_path}")

        # 2. 打开 PDF 并准备渲染
        print(f"[Info] 正在加载 PDF 文档: {pdf_path.name}")
        doc = fitz.open(str(pdf_path))
        page_count = doc.page_count
        
        # 确定渲染精度 (DPI)
        dpi = 350 # 默认 350 DPI 足够 OCR 和 1080P 视频使用
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        out_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "pdf_path": str(pdf_path),
            "page_count": page_count,
            "dpi": dpi,
            "rendered_range": [start_page, end_page],
            "pages": []
        }

        # 3. 仅渲染目标区间
        target_pages = range(start_page, end_page + 1)
        total_to_render = len(target_pages)
        print(f"[Info] 开始执行页面渲染任务: 区间 {start_page} 至 {end_page} (共 {total_to_render} 页)")

        for i, pn in enumerate(target_pages):
            idx = pn - 1 # PDF 索引从 0 开始
            if idx < 0 or idx >= page_count:
                print(f"[Warning] 目标页码 {pn} 超出文档范围，已自动跳过。")
                continue

            page = doc.load_page(idx)
            # 渲染为图片 (忽略透明度，背景纯白)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_name = f"{pn:04d}.png"
            img_path = out_dir / img_name
            
            pix.save(str(img_path))
            
            # 记录本页元数据
            meta["pages"].append({
                "page_no": pn,
                "width": int(pix.width),
                "height": int(pix.height),
                "img_path": f"work/pages/{img_name}"
            })

            _emit_progress(i + 1, total_to_render, f"正在渲染页面: {img_name}")

        doc.close()

        # 4. 保存元数据供后续脚本使用
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        
        print(f"[Success] 页面渲染任务完成，输出目录: {out_dir}")
        print(f"[Success] 渲染元数据已同步更新: {meta_path.name}")
        return 0

    except Exception as e:
        print("[Error] 图像渲染模块执行异常:", e, file=sys.stderr)
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    raise SystemExit(main())