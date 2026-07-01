from __future__ import annotations

"""
04_index.py (文本特征向量化与检索索引构建模块)

功能说明：
1. 提取清理：读取 OCR 结构化结果，并切分为标准文本行。
2. 纯净特征：提取单行文本的绝对语义，剥离上下文污染，保障精准定位。
3. 向量索引：利用 FAISS 构建局部文本语义的稠密向量检索数据库。
"""

import json
import os
import sys
from pathlib import Path
import yaml

def _emit_progress(pct: float, msg: str = ""):
    print("@@PROGRESS@@" + json.dumps({"pct": float(pct), "msg": msg}, ensure_ascii=False), flush=True)

def main():
    _emit_progress(10.0, "正在准备构建语义向量索引...")
    ocr_file = Path("work/ocr/ocr_pages_clean.jsonl")
    
    if not ocr_file.exists():
        print(f"[Error] 未找到 OCR 清洗结果: {ocr_file}。请检查前置的文本提取模块是否执行成功。", file=sys.stderr)
        return 1
        
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')
    except Exception as e:
        print(f"[Error] 加载模型库 sentence_transformers 失败: {e}", file=sys.stderr)
        return 1

    try:
        import faiss
        import numpy as np
    except Exception as e:
        print(f"[Error] 缺失必要的向量数据库或计算依赖库: {e}", file=sys.stderr)
        return 1

    lines_data = []
    with open(ocr_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            page_data = json.loads(line)
            
            pno_raw = page_data.get("page", page_data.get("page_no", page_data.get("page_num", page_data.get("page_idx", 0))))
            try:
                pno = int(pno_raw)
            except:
                pno = 0
                
            if pno == 0:
                for k in ["image_path", "img_path", "image", "img", "file_name", "filename"]:
                    if k in page_data:
                        try:
                            pno = int(Path(page_data[k]).stem)
                            break
                        except:
                            pass
            
            blocks = page_data.get("blocks", page_data.get("lines", []))
            for b in blocks:
                text = b.get("text", "").strip()
                if not text: continue
                lines_data.append({
                    "page": pno,
                    "bbox": b.get("bbox", [0,0,0,0]),
                    "text": text
                })

    if not lines_data:
        print("[Error] OCR 解析得到的文本数据为空，中止构建向量索引。", file=sys.stderr)
        return 1

    _emit_progress(40.0, f"正在提取 {len(lines_data)} 条文本序列的稠密向量特征...")
    
    # 【核心修复】取消滑动窗口拼接，回归纯净文本映射，消除滞后错位感
    texts = ["passage: " + x["text"] for x in lines_data]
    embeddings = model.encode(texts, normalize_embeddings=True)
    
    _emit_progress(80.0, "正在构建 FAISS 向量检索数据库...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    
    out_dir = Path("work/index")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    faiss.write_index(index, str(out_dir / "lines.faiss"))
    
    with open(out_dir / "lines_meta.jsonl", "w", encoding="utf-8") as f:
        for item in lines_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    min_p = min((x["page"] for x in lines_data))
    max_p = max((x["page"] for x in lines_data))
    _emit_progress(100.0, f"语义向量索引构建完毕 (覆盖页码: {min_p} - {max_p})")
    return 0

if __name__ == "__main__":
    sys.exit(main())