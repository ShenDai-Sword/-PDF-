from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import yaml

def load_cfg() -> dict:
    p = Path("configs/project.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}

def _emit_progress(pct: float, msg: str = ""):
    print("@@PROGRESS@@" + json.dumps({"pct": float(pct), "msg": msg}, ensure_ascii=False), flush=True)

def is_valid_jump(a: dict, b: dict) -> bool:
    if b['page'] < a['page']: return False
    if b['page'] - a['page'] > 50: return False 
    if b['page'] == a['page'] and b['bbox'][1] < a['bbox'][1] - 50: return False 
    return True

def main():
    cfg = load_cfg()
    _emit_progress(5.0, "正在初始化语义分析模型与向量检索索引...")
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')
    except Exception as e:
        print(f"[Error] 缺失库 sentence_transformers: {e}", file=sys.stderr)
        return 1

    try:
        import faiss
    except Exception as e:
        print(f"[Error] 缺失库 faiss: {e}", file=sys.stderr)
        return 1

    words_path = Path("work/asr/asr_words.json")
    index_path = Path("work/index/lines.faiss")
    meta_path = Path("work/index/lines_meta.jsonl")

    missing = []
    if not words_path.exists(): missing.append(str(words_path))
    if not index_path.exists(): missing.append(str(index_path))
    if not meta_path.exists(): missing.append(str(meta_path))
    
    if missing:
        print(f"[Error] 找不到核心数据文件: \n" + "\n".join(missing), file=sys.stderr)
        return 1

    asr_words = json.loads(words_path.read_text(encoding="utf-8"))
    index = faiss.read_index(str(index_path))
    meta = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    _emit_progress(10.0, "正在进行文本序列重组与特征聚合...")
    
    sim_threshold = float(cfg.get("sync", {}).get("sim_thr", 0.6))
    block_words = int(cfg.get("sync", {}).get("block_words", 10))
    start_page = int(cfg.get("align", {}).get("start_page", 1))
    
    asr_data = []
    temp_words = []
    for w in asr_words:
        temp_words.append(w)
        txt = w.get("text", "")
        if len(temp_words) >= block_words or any(p in txt for p in "。！？，,!?"):
            seg_text = "".join([x.get("text", "") for x in temp_words])
            asr_data.append({
                "start": temp_words[0]["start"],
                "end": temp_words[-1]["end"],
                "text": seg_text
            })
            temp_words = []
            
    if temp_words:
        seg_text = "".join([x.get("text", "") for x in temp_words])
        asr_data.append({
            "start": temp_words[0]["start"],
            "end": temp_words[-1]["end"],
            "text": seg_text
        })

    _emit_progress(20.0, "执行检索 (已移除跨页惩罚公式)...")
    
    anchors = []
    expected_page = start_page 
    
    for i, seg in enumerate(asr_data):
        text = "query: " + seg["text"]
        emb = model.encode([text], normalize_embeddings=True)
        D, I = index.search(emb, 5)
        
        candidates = []
        for k in range(5):
            sim = float(D[0][k])
            if sim > sim_threshold: 
                hit = meta[I[0][k]]
                # 极简模式：无视跨页距离，仅以纯粹的向量相似度作为唯一入选标准
                candidates.append({
                    "idx": i, "sim": sim,
                    "page": hit["page"], "bbox": hit["bbox"], "text": seg["text"]
                })
                
        if candidates:
            # 挑选原始分数最高的那一个
            best_candidate = max(candidates, key=lambda x: x["sim"])
            anchors.append(best_candidate)
            # 依然保留 expected_page 的更新，以备后续拓展，但不参与本次任何计算
            expected_page = best_candidate["page"]
            
        _emit_progress(20.0 + (i / len(asr_data)) * 40.0, "正在计算与校验全局对齐锚点...")

    _emit_progress(70.0, "执行动态规划过滤，锁定时间轴同步...")
    
    lis_anchors = []
    if anchors:
        dp = [1] * len(anchors)
        prev = [-1] * len(anchors)
        for i in range(1, len(anchors)):
            for j in range(i):
                if is_valid_jump(anchors[j], anchors[i]):
                    if dp[j] + 1 > dp[i]:
                        dp[i] = dp[j] + 1
                        prev[i] = j
        max_idx = dp.index(max(dp))
        curr = max_idx
        while curr != -1:
            lis_anchors.insert(0, anchors[curr])
            curr = prev[curr]

    _emit_progress(85.0, "正在构建镜头序列数据...")
    
    timeline = []
    current_page = lis_anchors[0]["page"] if lis_anchors else start_page
    current_bbox = lis_anchors[0]["bbox"] if lis_anchors else [0, 0, 100, 100]
    anchor_dict = {a["idx"]: a for a in lis_anchors}
    
    for i, seg in enumerate(asr_data):
        if i in anchor_dict:
            current_page = anchor_dict[i]["page"]
            current_bbox = anchor_dict[i]["bbox"]
            has_box = True
        else:
            has_box = False 

        out_seg = {
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"],
            "page": current_page,
            "bbox": current_bbox if has_box else None 
        }
        timeline.append(out_seg)

    Path("work/asr/timeline_render.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _emit_progress(100.0, f"时间轴对齐处理完毕，共生成 {len(lis_anchors)} 个高置信度同步锚点。")
    return 0

if __name__ == "__main__":
    sys.exit(main())