from __future__ import annotations

import sys
import json

def _emit_progress(pct: float, msg: str = ""):
    print("@@PROGRESS@@" + json.dumps({"pct": float(pct), "msg": msg}, ensure_ascii=False), flush=True)

def main():
    _emit_progress(100.0, "当前判读逻辑已整合至对齐引擎，节点自动放行")
    print("[Info] 文本属性判读模块已废弃，其功能已合并至全局锚点对齐算法 (06_align_pages.py)。")
    print("[Success] 当前任务节点状态验证通过，准备进入时间轴对齐阶段。")
    return 0

if __name__ == "__main__":
    sys.exit(main())