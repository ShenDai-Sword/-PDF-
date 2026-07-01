from __future__ import annotations

import sys
import os
import multiprocessing
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Sequence, Dict, Any
import yaml
import ctypes
import runpy
import json
import hashlib
import re
import time as _time
from datetime import datetime

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IS_FROZEN = getattr(sys, "frozen", False)
APP_DIR = Path(sys.executable).parent if IS_FROZEN else PROJECT_ROOT
RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", str(PROJECT_ROOT)))

os.chdir(str(APP_DIR))

for _p in [str(APP_DIR), str(RESOURCE_ROOT), str(RESOURCE_ROOT / "src")]:
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

def resource_path(rel: str) -> str:
    return str((RESOURCE_ROOT / rel).resolve())

def script_path(rel: str) -> Path:
    return Path(resource_path(rel)) if IS_FROZEN else (PROJECT_ROOT / rel).resolve()

from PySide6.QtCore import QProcess, Qt, QTimer, QRectF, Signal, QProcessEnvironment
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QPen, QIntValidator, QDoubleValidator
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QComboBox, QTextEdit, QGroupBox, QFormLayout, QGridLayout,
    QMessageBox, QProgressBar, QSizePolicy, QFrame, QDialog, QScrollArea, QScrollBar
)

CFG_PATH = APP_DIR / "configs" / "project.yaml"
CACHE_ROOT = APP_DIR / "cache" / "books"
WORK_DIR = APP_DIR / "work"
WORK_PAGES_DIR = WORK_DIR / "pages"
WORK_OCR_DIR = WORK_DIR / "ocr"
WORK_INDEX_DIR = WORK_DIR / "index"
WORK_MARKER = WORK_DIR / "book_marker.json"

GLOBAL_STYLE = """
QWidget { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; color: #333333; font-size: 13px; }
QPushButton { background-color: #e0e0e0; border: 1px solid #888888; border-radius: 0px; padding: 6px 12px; }
QPushButton:hover { background-color: #d0d0d0; }
QPushButton:pressed { background-color: #c0c0c0; }
QPushButton:disabled { background-color: #f0f0f0; color: #999999; border: 1px solid #cccccc; }
QLineEdit, QComboBox, QTextEdit { border: 1px solid #888888; border-radius: 0px; background-color: #ffffff; padding: 4px; }
QGroupBox { border: 1px solid #aaaaaa; border-radius: 0px; margin-top: 12px; padding-top: 10px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px 0 3px; }
QProgressBar { border: 1px solid #888888; border-radius: 0px; background-color: #eeeeee; text-align: center; }
"""

def ensure_workspace():
    (APP_DIR / "configs").mkdir(parents=True, exist_ok=True)
    (APP_DIR / "inputs").mkdir(parents=True, exist_ok=True)
    (APP_DIR / "work").mkdir(parents=True, exist_ok=True)
    (APP_DIR / "outputs").mkdir(parents=True, exist_ok=True)
    if not CFG_PATH.exists():
        src_cfg = Path(resource_path("configs/project.yaml"))
        if src_cfg.exists(): CFG_PATH.write_text(src_cfg.read_text(encoding="utf-8"), encoding="utf-8")

def load_cfg() -> dict:
    ensure_workspace()
    if not CFG_PATH.exists(): return {}
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

def save_cfg(cfg: dict) -> None:
    ensure_workspace()
    CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CFG_PATH.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

@dataclass
class Cmd:
    title: str; program: str; args: List[str]; workdir: str; step_key: str

def _absify(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (APP_DIR / pp).resolve()

class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("参数调优 (project.yaml)")
        self.resize(450, 550)
        self.setStyleSheet(GLOBAL_STYLE)
        
        self.cfg = load_cfg()
        self.param_map = [
            ("runtime", "cpu_threads", "CPU性能榨取上限 (核心数)", int),
            ("sync", "block_words", "语音识别每句字数上限", int),
            ("sync", "sim_thr", "语音识别像不像文本及格线 (原0.68)", float),
            ("sync", "display_thr", "视觉显示阈值 (字色高亮灵敏度)", float),
            ("sync", "entry_thr", "字幕提前高亮预判 (秒)", float),
            ("sync", "delta_thr", "ASR字级延迟宽容度 (防吞字误差)", float),
            ("sync", "target_y_rate", "字幕垂直落点 (0顶端~1底端)", float),
            ("sync", "smooth_transition", "平滑过渡时长 (滚动丝滑度秒数)", float),
            ("video", "width", "成片宽度 (像素)", int),
            ("video", "height", "成片高度 (像素)", int),
            ("video", "fps", "成片帧率 (FPS)", int),
            ("video", "audio_bitrate", "音频比特率 (如 192k)", str),
            ("video", "chunk_seconds", "防闪退分段渲染长 (秒)", int)
        ]
        self.edits = {}

        main_lay = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        
        container = QWidget()
        form_lay = QFormLayout(container)
        form_lay.setContentsMargins(10, 10, 20, 10)
        form_lay.setSpacing(12)

        for cat, key, desc, typ in self.param_map:
            val = self.cfg.get(cat, {}).get(key, "")
            ed = QLineEdit(str(val))
            if typ == int:
                ed.setValidator(QIntValidator())
            elif typ == float:
                ed.setValidator(QDoubleValidator())
            self.edits[(cat, key)] = (ed, typ)
            lbl = QLabel(desc)
            lbl.setStyleSheet("font-weight: bold; color: #444;")
            form_lay.addRow(lbl, ed)

        scroll.setWidget(container)
        main_lay.addWidget(scroll)

        btn_box = QHBoxLayout()
        btn_box.addStretch()
        btn_save = QPushButton("保存更新")
        btn_save.setStyleSheet("background-color: #4a90e2; color: white; font-weight: bold; padding: 6px 20px; border: none;")
        btn_save.clicked.connect(self.save_and_close)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_save)
        main_lay.addLayout(btn_box)

    def save_and_close(self):
        for (cat, key), (ed, typ) in self.edits.items():
            raw_val = ed.text().strip()
            if cat not in self.cfg:
                self.cfg[cat] = {}
            try:
                if typ == int:
                    self.cfg[cat][key] = int(raw_val)
                elif typ == float:
                    self.cfg[cat][key] = float(raw_val)
                else:
                    self.cfg[cat][key] = str(raw_val)
            except ValueError:
                QMessageBox.warning(self, "类型错误", f"参数 [{key}] 的值 '{raw_val}' 不符合格式要求！")
                return
        save_cfg(self.cfg)
        self.accept()

class StepBadge(QWidget):
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(2)
        self.square = QLabel(); self.square.setFixedSize(14, 14)
        self.square.setStyleSheet("background:#9e9e9e; border-radius:0px;") 
        self.square.setToolTip(text)
        self.label = QLabel(text); self.label.setAlignment(Qt.AlignHCenter); self.label.setStyleSheet("font-size:11px; color:#333;")
        lay.addWidget(self.square, alignment=Qt.AlignHCenter); lay.addWidget(self.label)
    def set_gray(self): self.square.setStyleSheet("background:#9e9e9e; border-radius:0px;")
    def set_green(self): self.square.setStyleSheet("background:#2e7d32; border-radius:0px;") 
    def set_yellow(self): self.square.setStyleSheet("background:#d79921; border-radius:0px;") 
    def set_red(self): self.square.setStyleSheet("background:#d32f2f; border-radius:0px;")

def preview_pdf_page_count(pdf_path: Path) -> int:
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        try: return int(doc.page_count)
        finally: doc.close()
    except Exception: return 0

def render_pdf_page_pixmap(pdf_path: Path, page_no_1: int, max_side: int = 2000) -> Optional[QPixmap]:
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        try:
            idx = max(0, int(page_no_1) - 1)
            if idx >= doc.page_count: return None
            page = doc.load_page(idx)
            rect = page.rect
            longest = max(float(rect.width), float(rect.height), 1.0)
            scale = max(1.0, float(max_side) / longest)
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            qpix = QPixmap()
            qpix.loadFromData(pix.tobytes('png'))
            return qpix
        finally: doc.close()
    except Exception: return None

class ClickableLabel(QLabel):
    clicked = Signal()
    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.clicked.emit()
            ev.accept()
            return
        super().mousePressEvent(ev)

class SentenceSelectorWidget(QWidget):
    shiftRequested = Signal(int)
    scrollRequested = Signal(int)

    def __init__(self, is_start_page=True, parent=None):
        super().__init__(parent)
        self.is_start_page = is_start_page
        self.setAttribute(Qt.WA_StyledBackground, True)
        
        self.setStyleSheet("""
            SentenceSelectorWidget { background-color: rgba(25, 25, 25, 215); border: none; }
            QLabel { border: none; background: transparent; font-family: "Source Han Sans SC", "Source Han Sans CN", "Noto Sans SC", "Microsoft YaHei", sans-serif; }
        """)
        
        grid_lay = QGridLayout(self)
        grid_lay.setContentsMargins(0, 4, 0, 4)
        grid_lay.setSpacing(0)
        
        self.labels = []
        for i in range(15):
            lbl = ClickableLabel("")
            lbl.setWordWrap(True)
            lbl.setMinimumHeight(20)
            lbl.setAlignment(Qt.AlignCenter)
            if i == 7:
                lbl.setStyleSheet("color: #d79921; font-weight: bold; font-size: 14px;") 
            else:
                lbl.setStyleSheet("color: #c0c0c0; font-size: 12px;") 
                
            lbl.clicked.connect(lambda idx=i: self._on_label_clicked(idx))
            self.labels.append(lbl)
            
            if self.is_start_page:
                grid_lay.addWidget(self.labels[i], i, 1)
            else:
                grid_lay.addWidget(self.labels[i], i, 0)
        
        self.scrollbar = QScrollBar(Qt.Vertical)
        self.scrollbar.setStyleSheet("""
            QScrollBar:vertical { background: rgba(128,128,128,40); width: 10px; margin: 0px; border-radius: 5px; border: none; }
            QScrollBar::handle:vertical { background: rgba(200,200,200,90); border-radius: 5px; min-height: 20px; border: none; }
            QScrollBar::handle:vertical:hover { background: rgba(200,200,200,160); }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
        """)
        self.scrollbar.valueChanged.connect(self._on_scrollbar_moved)
        self._block_scroll_signal = False
        
        sc_container = QWidget()
        sc_container.setFixedWidth(15) 
        sc_lay = QHBoxLayout(sc_container)
        sc_lay.setSpacing(0)
        sc_lay.addWidget(self.scrollbar)
        
        if self.is_start_page:
            sc_lay.setContentsMargins(5, 10, 0, 10)
            grid_lay.addWidget(sc_container, 0, 0, 15, 1)
            grid_lay.setColumnStretch(1, 1)
        else:
            sc_lay.setContentsMargins(0, 10, 5, 10)
            grid_lay.addWidget(sc_container, 0, 1, 15, 1)
            grid_lay.setColumnStretch(0, 1)
            
        self.hide()

    def mousePressEvent(self, ev):
        ev.accept()
    def mouseMoveEvent(self, ev):
        ev.accept()
    def mouseReleaseEvent(self, ev):
        ev.accept()

    def set_highlight_color(self, color_hex: str):
        self.labels[7].setStyleSheet(f"color: {color_hex}; font-weight: bold; font-size: 14px;")

    def _on_label_clicked(self, i: int):
        delta = i - 7
        if delta != 0:
            self.shiftRequested.emit(delta)

    def wheelEvent(self, ev):
        delta = ev.angleDelta().y()
        if delta > 0:
            self.shiftRequested.emit(-1)
        elif delta < 0:
            self.shiftRequested.emit(1)
        ev.accept()

    def _on_scrollbar_moved(self, val):
        if not self._block_scroll_signal:
            self.scrollRequested.emit(val)

    def set_scroll_range(self, max_val):
        self._block_scroll_signal = True
        self.scrollbar.setRange(0, max_val)
        self._block_scroll_signal = False

    def set_scroll_value(self, val):
        self._block_scroll_signal = True
        self.scrollbar.setValue(val)
        self._block_scroll_signal = False

    def update_labels(self, segments: List[dict], current_idx: int):
        for i in range(15):
            offset = i - 7
            target_idx = current_idx + offset
            if 0 <= target_idx < len(segments):
                self.labels[i].setText(segments[target_idx].get("text", "").strip())
            else:
                self.labels[i].setText("")

class PdfPagePreviewWidget(QWidget):
    boxRatioChanged = Signal(float)
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._box_enabled = True; self._box_ratio = 0.0; self._dragging = False; self._locked = False
        self._status = '请输入页码后加载预览。'
        self.setMinimumSize(280, 400); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setStyleSheet('background:#1e1e1e; border:1px solid #888; border-top: none; border-radius:0px;')

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        for child in self.children():
            if isinstance(child, SentenceSelectorWidget):
                child.setGeometry(self.rect())

    def clear_preview(self, status: str = ''):
        self._pixmap = None; self._status = status or '等待输入数据。'; self.update()
    def set_preview(self, pixmap: QPixmap, page_no: int, page_count: int):
        self._pixmap = pixmap; self._status = ''; self.update()
    def set_box_ratio(self, ratio: float):
        try: ratio = float(ratio)
        except: ratio = 0.0
        self._box_ratio = max(0.0, min(1.0, ratio)); self.update()
    def set_locked(self, locked: bool):
        self._locked = bool(locked); self.update()
    def _image_rect(self) -> Optional[QRectF]:
        if not self._pixmap or self._pixmap.isNull(): return None
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        ww, wh = max(1.0, float(self.width()) - 16.0), max(1.0, float(self.height()) - 16.0)
        scale = min(ww / pw, wh / ph)
        dw, dh = pw * scale, ph * scale
        x, y = (float(self.width()) - dw) * 0.5, (float(self.height()) - dh) * 0.5
        return QRectF(x, y, dw, dh)
    def _box_rect(self) -> Optional[QRectF]:
        rect = self._image_rect()
        if not rect: return None
        box_w = rect.width(); box_h = box_w * 9.0 / 16.0
        x = rect.x()
        if box_h > rect.height():
            box_h = rect.height(); box_w = box_h * 16.0 / 9.0
            x = rect.x() + (rect.width() - box_w) * 0.5
        travel = max(0.0, rect.height() - box_h)
        y = rect.y() + travel * float(self._box_ratio)
        return QRectF(x, max(rect.y(), min(rect.bottom() - box_h, y)), box_w, box_h)
    def _update_ratio_from_pos(self, y: float):
        if not self._box_enabled or self._locked: return
        rect = self._image_rect(); box = self._box_rect()
        if not rect or not box: return
        travel = max(0.0, rect.height() - box.height())
        ratio = 0.0 if travel <= 1e-6 else (float(y) - box.height() * 0.5 - rect.y()) / travel
        ratio = max(0.0, min(1.0, ratio))
        if abs(ratio - float(self._box_ratio)) >= 0.0005:
            self._box_ratio = ratio; self.boxRatioChanged.emit(float(ratio)); self.update()
    def mousePressEvent(self, ev):
        if self._box_enabled and not self._locked and ev.button() == Qt.LeftButton:
            box = self._box_rect()
            if box and box.adjusted(-10, -10, 10, 10).contains(ev.position()):
                self._dragging = True; self._update_ratio_from_pos(ev.position().y()); ev.accept(); return
        super().mousePressEvent(ev)
    def mouseMoveEvent(self, ev):
        if self._dragging: self._update_ratio_from_pos(ev.position().y()); ev.accept(); return
        super().mouseMoveEvent(ev)
    def mouseReleaseEvent(self, ev):
        self._dragging = False; super().mouseReleaseEvent(ev)
    def paintEvent(self, ev):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing, True); p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor('#1e1e1e'))
        rect = self._image_rect()
        if not rect or not self._pixmap or self._pixmap.isNull():
            p.setPen(QColor('#aaaaaa')); p.drawText(self.rect().adjusted(18, 18, -18, -18), Qt.AlignCenter | Qt.TextWordWrap, self._status)
            p.end(); return
        p.drawPixmap(rect, self._pixmap, QRectF(0.0, 0.0, float(self._pixmap.width()), float(self._pixmap.height())))
        box = self._box_rect()
        if self._box_enabled and box:
            pen = QPen(QColor('#2e7d32')); pen.setWidth(3); p.setPen(pen); p.setBrush(Qt.NoBrush); p.drawRect(box)
        p.end()

class TaskPage(QWidget):
    def __init__(self, main_window, task_index):
        super().__init__()
        self.main_window = main_window
        self.task_index = task_index
        self.cfg = load_cfg()
        
        self.is_ready = False
        self.is_running = False
        
        self._manual_start_box_ratio = 0.0
        self._manual_end_box_ratio = 0.0
        self._manual_controls_locked = False
        self._pdf_full = ""
        self._audio_full = ""
        self._video_full = ""
        self._out_dir_full = ""
        self._out_name_part = ""

        self._intercept_phase = 0  
        self._render_steps = []
        self._current_render_step_idx = 0
        
        self.asr_segments = []
        self.asr_words = []
        
        self.indices = {
            'main': {'start': 0, 'end': 0, 'start_page': '', 'end_page': ''}, 
            'hook': {'start': -1, 'end': -1, 'start_page': '', 'end_page': ''}
        }
        self.current_track = 'main'
        self.start_idx = 0
        self.end_idx = 0

        main_layout = QHBoxLayout(self); main_layout.setContentsMargins(10, 10, 10, 10); main_layout.setSpacing(15)

        left_panel = QWidget(); left_layout = QVBoxLayout(left_panel); left_layout.setContentsMargins(0,0,0,0)
        start_header = QHBoxLayout()
        lbl_start_title = QLabel("起始页"); lbl_start_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        start_header.addWidget(lbl_start_title)
        self.btn_prev_task = QPushButton("上一个任务")
        self.btn_prev_task.clicked.connect(self.go_prev)
        start_header.addWidget(self.btn_prev_task)
        start_header.addStretch(1) 
        left_layout.addLayout(start_header)
        
        start_status_lay = QHBoxLayout()
        self.lb_start_status = QLabel("等待加载...")
        self.lb_start_status.setStyleSheet("color: #666;")
        
        search_start_lay = QHBoxLayout()
        search_start_lay.setSpacing(0)
        self.btn_search_start_prev = QPushButton("<")
        self.btn_search_start_next = QPushButton(">")
        self.btn_search_start_prev.setFixedSize(24, 24)
        self.btn_search_start_next.setFixedSize(24, 24)
        self.btn_search_start_prev.setStyleSheet("QPushButton { background-color: #e0e0e0; border: 1px solid #888; border-right: none; border-top-left-radius: 3px; border-bottom-left-radius: 3px; font-weight: bold; } QPushButton:pressed { background-color: #c0c0c0; }")
        self.btn_search_start_next.setStyleSheet("QPushButton { background-color: #e0e0e0; border: 1px solid #888; border-left: none; border-top-right-radius: 3px; border-bottom-right-radius: 3px; font-weight: bold; } QPushButton:pressed { background-color: #c0c0c0; }")
        self.ed_search_start = QLineEdit()
        self.ed_search_start.setPlaceholderText("搜索关键词")
        self.ed_search_start.setFixedSize(120, 24)
        self.ed_search_start.setStyleSheet("border: 1px solid #888; padding: 2px 5px; background: rgba(255,255,255,180); border-radius: 0px;")
        
        self.btn_search_start_prev.clicked.connect(lambda: self.search_keyword('start', -1))
        self.btn_search_start_next.clicked.connect(lambda: self.search_keyword('start', 1))
        
        search_start_lay.addWidget(self.btn_search_start_prev)
        search_start_lay.addWidget(self.ed_search_start)
        search_start_lay.addWidget(self.btn_search_start_next)

        start_status_lay.addWidget(self.lb_start_status)
        start_status_lay.addSpacing(20)
        start_status_lay.addLayout(search_start_lay)
        start_status_lay.addStretch(1)
        left_layout.addLayout(start_status_lay)
        
        self.preview_start = PdfPagePreviewWidget()
        self.preview_start.boxRatioChanged.connect(self.on_manual_start_box_ratio_changed)
        self.start_selector = SentenceSelectorWidget(is_start_page=True, parent=self.preview_start) 
        left_layout.addWidget(self.preview_start, 1)

        row_start_ctrl = QHBoxLayout()
        self.ed_manual_start_page = QLineEdit(); self.ed_manual_start_page.setPlaceholderText("页码"); self.ed_manual_start_page.setValidator(QIntValidator(1, 999999))
        self.ed_manual_start_page.textChanged.connect(lambda: self.refresh_preview('start')); self.ed_manual_start_page.textChanged.connect(self.update_start_button_state)
        btn_prev_start = QPushButton("<"); btn_prev_start.clicked.connect(lambda: self.shift_page('start', -1))
        btn_next_start = QPushButton(">"); btn_next_start.clicked.connect(lambda: self.shift_page('start', 1))
        row_start_ctrl.addWidget(btn_prev_start); row_start_ctrl.addWidget(self.ed_manual_start_page, 1); row_start_ctrl.addWidget(btn_next_start)
        left_layout.addLayout(row_start_ctrl)
        main_layout.addWidget(left_panel, 2)

        mid_panel = QWidget(); mid_panel.setMaximumWidth(450); mid_layout = QVBoxLayout(mid_panel); mid_layout.setContentsMargins(0,0,0,0)
        mid_header = QHBoxLayout()
        lbl_mid_title = QLabel(f"控制中心 (任务 {self.task_index + 1})"); lbl_mid_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        mid_header.addWidget(lbl_mid_title)
        
        mid_header.addStretch(1) 
        
        self.btn_manual_start = QPushButton("手动截流指定首尾句")
        self.btn_manual_start.setCheckable(True)
        self.btn_manual_start.setFixedSize(140, 26)
        self.btn_manual_start.setStyleSheet("""
            QPushButton { background-color: #e0e0e0; border: 1px solid #888; padding: 4px; color: #333333; font-size: 12px; font-weight: bold; }
            QPushButton:pressed { background-color: #a0a0a0; }
            QPushButton:checked { background-color: #7a7a7a; color: #ffffff; border: 1px solid #444; }
        """)
        
        self.btn_enable_hook = QPushButton("高能预放")
        self.btn_enable_hook.setCheckable(True)
        self.btn_enable_hook.setFixedSize(140, 26)
        self.btn_enable_hook.setStyleSheet("""
            QPushButton { background-color: #e0e0e0; border: 1px solid #888; padding: 4px; color: #333333; font-size: 12px; font-weight: bold; }
            QPushButton:pressed { background-color: #a0a0a0; }
            QPushButton:checked { background-color: #b06a6a; color: #ffffff; border: 1px solid #444; }
        """)
        
        mid_header.addWidget(self.btn_manual_start)
        mid_header.addWidget(self.btn_enable_hook)
        mid_layout.addLayout(mid_header)

        gb_in = QGroupBox("输入输出配置"); fl_in = QFormLayout(gb_in)
        self.ed_pdf = QLineEdit(); self.ed_pdf.setReadOnly(True)
        self.btn_pick_pdf = QPushButton("..."); self.btn_pick_pdf.setFixedWidth(30); self.btn_pick_pdf.clicked.connect(self.pick_pdf)
        row_pdf = QHBoxLayout(); row_pdf.setContentsMargins(0,0,0,0); row_pdf.addWidget(self.ed_pdf); row_pdf.addWidget(self.btn_pick_pdf)
        fl_in.addRow("PDF:", row_pdf)

        self.cb_media_src = QComboBox(); self.cb_media_src.addItems(["音频文件", "视频文件(提取)"]); self.cb_media_src.setCurrentIndex(1)
        self.cb_media_src.currentIndexChanged.connect(self.on_media_src_change)
        fl_in.addRow("音频来源:", self.cb_media_src)

        self.lbl_media = QLabel("视频:"); self.ed_media = QLineEdit(); self.ed_media.setReadOnly(True)
        self.btn_pick_media = QPushButton("..."); self.btn_pick_media.setFixedWidth(30); self.btn_pick_media.clicked.connect(self.pick_media)
        row_media = QHBoxLayout(); row_media.setContentsMargins(0,0,0,0); row_media.addWidget(self.ed_media); row_media.addWidget(self.btn_pick_media)
        fl_in.addRow(self.lbl_media, row_media)

        self.ed_out = QLineEdit(); self.ed_out.setReadOnly(True)
        self.btn_pick_outdir = QPushButton("..."); self.btn_pick_outdir.setFixedWidth(30); self.btn_pick_outdir.clicked.connect(self.pick_out_dir)
        row_out = QHBoxLayout(); row_out.setContentsMargins(0,0,0,0); row_out.addWidget(self.ed_out); row_out.addWidget(self.btn_pick_outdir)
        fl_in.addRow("输出:", row_out)
        mid_layout.addWidget(gb_in)

        gb_run = QGroupBox("运行参数"); fl_run = QFormLayout(gb_run)
        self.cb_device = QComboBox(); self.cb_device.addItems(["auto", "cpu", "cuda"]); fl_run.addRow("设备:", self.cb_device)
        self.cb_asr = QComboBox(); self.cb_asr.addItems(["whisper(small)", "whisper(medium)", "whisper(large-v3)"]); fl_run.addRow("ASR:", self.cb_asr)
        mid_layout.addWidget(gb_run)

        gb_status = QGroupBox("处理进度"); v_status = QVBoxLayout(gb_status)
        badge_l = QHBoxLayout(); self.badges: Dict[str, StepBadge] = {}
        self.step_order = [("audio", "音频"), ("asr", "ASR"), ("extract", "抽页"), ("ocr", "OCR"), ("index", "索引"), ("classify", "判读"), ("align", "对齐"), ("render", "渲染"), ("merge", "合成")]
        for k, name in self.step_order: b = StepBadge(name); self.badges[k] = b; badge_l.addWidget(b)
        badge_l.addStretch(1)
        
        self.wrap_track_toggle = QWidget()
        self.wrap_track_toggle.setFixedSize(160, 32)
        
        self.frm_track_toggle = QFrame(self.wrap_track_toggle)
        self.frm_track_toggle.setGeometry(0, 0, 160, 28)
        self.frm_track_toggle.setStyleSheet("QFrame { background-color: #e0e0e0; border: 1px solid #888; border-radius: 4px; }")
        lay_toggle = QHBoxLayout(self.frm_track_toggle)
        lay_toggle.setContentsMargins(0, 0, 0, 0)
        lay_toggle.setSpacing(0)
        
        self.btn_track_main = QPushButton("正片轨")
        self.btn_track_main.setCursor(Qt.PointingHandCursor)
        self.btn_track_main.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_track_hook = QPushButton("预放轨")
        self.btn_track_hook.setCursor(Qt.PointingHandCursor)
        self.btn_track_hook.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        lay_toggle.addWidget(self.btn_track_main)
        lay_toggle.addWidget(self.btn_track_hook)
        
        badge_l.addWidget(self.wrap_track_toggle)
        self.wrap_track_toggle.setVisible(False)
        v_status.addLayout(badge_l)

        row_step_prog = QHBoxLayout(); row_step_prog.addWidget(QLabel("当前:"))
        self.step_progress = QProgressBar(); self.step_progress.setRange(0, 10000); self.step_progress.setValue(0)
        self.step_progress.setTextVisible(False); self.step_progress.setFixedHeight(10)
        self.step_progress.setStyleSheet("QProgressBar::chunk { background-color: #2e7d32; }")
        row_step_prog.addWidget(self.step_progress, 1)
        self.lbl_step_pct = QLabel("0.00%"); self.lbl_step_pct.setFixedWidth(50); self.lbl_step_pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter); self.lbl_step_pct.setStyleSheet("font-weight: bold; color: #2e7d32;")
        row_step_prog.addWidget(self.lbl_step_pct); v_status.addLayout(row_step_prog)

        row_tot_prog = QHBoxLayout(); row_tot_prog.addWidget(QLabel("总计:"))
        self.progress = QProgressBar(); self.progress.setRange(0, 10000); self.progress.setValue(0); self.progress.setFormat("%p%")
        self.progress.setStyleSheet("QProgressBar::chunk { background-color: #66bb6a; }")
        row_tot_prog.addWidget(self.progress, 1); v_status.addLayout(row_tot_prog)

        self._elapsed_label = QLabel("耗时: 0分钟0秒"); self._elapsed_label.setAlignment(Qt.AlignRight); v_status.addWidget(self._elapsed_label)
        mid_layout.addWidget(gb_status)

        btn_row = QHBoxLayout()
        self._default_btn_text = "开始运行" if self.task_index == 0 else "预备运行"
        self.btn_start = QPushButton(self._default_btn_text); self.btn_start.setMinimumHeight(40); self.btn_start.clicked.connect(self.on_start_clicked)
        btn_row.addWidget(self.btn_start, 3)
        self.btn_cancel = QPushButton("取消"); self.btn_cancel.setMinimumHeight(40); self.btn_cancel.clicked.connect(self.cancel_run); self.btn_cancel.setEnabled(False)
        btn_row.addWidget(self.btn_cancel, 1)
        mid_layout.addLayout(btn_row)

        self.log = QTextEdit(); self.log.setReadOnly(True); mid_layout.addWidget(self.log, 1)
        main_layout.addWidget(mid_panel, 3)

        right_panel = QWidget(); right_layout = QVBoxLayout(right_panel); right_layout.setContentsMargins(0,0,0,0)
        end_header = QHBoxLayout()
        self.btn_next_task = QPushButton("下一个任务")
        self.btn_next_task.clicked.connect(self.go_next)
        end_header.addWidget(self.btn_next_task)
        end_header.addStretch(1) 
        
        self.btn_add_task = QPushButton("增加预备界面")
        self.btn_add_task.setFixedSize(140, 26)
        self.btn_add_task.setStyleSheet("""
            QPushButton { background-color: #e0e0e0; border: 1px solid #888; padding: 4px; color: #333333; font-size: 12px; font-weight: bold; }
            QPushButton:pressed { background-color: #a0a0a0; }
        """)
        self.btn_add_task.clicked.connect(lambda: self.main_window.add_new_task_page(prev_page=self))
        end_header.addWidget(self.btn_add_task)
        end_header.addSpacing(15)

        self.btn_settings = QPushButton("⚙ 调参设置")
        self.btn_settings.setFixedSize(80, 26)
        self.btn_settings.setStyleSheet("background-color: #e0e0e0; border: 1px solid #888; color: #333; font-size: 11px; padding: 0px;")
        self.btn_settings.clicked.connect(self.open_settings)
        end_header.addWidget(self.btn_settings)

        lbl_end_title = QLabel("结束页")
        lbl_end_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        lbl_end_title.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        end_header.addWidget(lbl_end_title)
        right_layout.addLayout(end_header)
        
        end_status_lay = QHBoxLayout()
        search_end_lay = QHBoxLayout()
        search_end_lay.setSpacing(0)
        self.btn_search_end_prev = QPushButton("<")
        self.btn_search_end_next = QPushButton(">")
        self.btn_search_end_prev.setFixedSize(24, 24)
        self.btn_search_end_next.setFixedSize(24, 24)
        self.btn_search_end_prev.setStyleSheet("QPushButton { background-color: #e0e0e0; border: 1px solid #888; border-right: none; border-top-left-radius: 3px; border-bottom-left-radius: 3px; font-weight: bold; } QPushButton:pressed { background-color: #c0c0c0; }")
        self.btn_search_end_next.setStyleSheet("QPushButton { background-color: #e0e0e0; border: 1px solid #888; border-left: none; border-top-right-radius: 3px; border-bottom-right-radius: 3px; font-weight: bold; } QPushButton:pressed { background-color: #c0c0c0; }")
        self.ed_search_end = QLineEdit()
        self.ed_search_end.setPlaceholderText("搜索关键词")
        self.ed_search_end.setFixedSize(120, 24)
        self.ed_search_end.setStyleSheet("border: 1px solid #888; padding: 2px 5px; background: rgba(255,255,255,180); border-radius: 0px;")
        
        self.btn_search_end_prev.clicked.connect(lambda: self.search_keyword('end', -1))
        self.btn_search_end_next.clicked.connect(lambda: self.search_keyword('end', 1))
        
        search_end_lay.addWidget(self.btn_search_end_prev)
        search_end_lay.addWidget(self.ed_search_end)
        search_end_lay.addWidget(self.btn_search_end_next)
        
        self.lb_end_status = QLabel("等待加载...")
        self.lb_end_status.setStyleSheet("color: #666;")
        
        end_status_lay.addStretch(1)
        end_status_lay.addLayout(search_end_lay)
        end_status_lay.addSpacing(20)
        end_status_lay.addWidget(self.lb_end_status)
        right_layout.addLayout(end_status_lay)
        
        self.preview_end = PdfPagePreviewWidget()
        self.preview_end.boxRatioChanged.connect(self.on_manual_end_box_ratio_changed)
        self.end_selector = SentenceSelectorWidget(is_start_page=False, parent=self.preview_end)
        right_layout.addWidget(self.preview_end, 1)

        row_end_ctrl = QHBoxLayout()
        self.ed_manual_end_page = QLineEdit(); self.ed_manual_end_page.setPlaceholderText("页码"); self.ed_manual_end_page.setValidator(QIntValidator(1, 999999))
        self.ed_manual_end_page.textChanged.connect(lambda: self.refresh_preview('end')); self.ed_manual_end_page.textChanged.connect(self.update_start_button_state)
        btn_prev_end = QPushButton("<"); btn_prev_end.clicked.connect(lambda: self.shift_page('end', -1))
        btn_next_end = QPushButton(">"); btn_next_end.clicked.connect(lambda: self.shift_page('end', 1))
        row_end_ctrl.addWidget(btn_prev_end); row_end_ctrl.addWidget(self.ed_manual_end_page, 1); row_end_ctrl.addWidget(btn_next_end)
        right_layout.addLayout(row_end_ctrl)
        main_layout.addWidget(right_panel, 2)

        self.queue: List[Cmd] = []; self.proc: Optional[QProcess] = None; self.step_index = 0
        self._run_timer = QTimer(self); self._run_timer.setInterval(250); self._run_timer.timeout.connect(self._update_elapsed_label)

        self.btn_manual_start.toggled.connect(self.start_selector.setVisible)
        self.btn_manual_start.toggled.connect(self.end_selector.setVisible)
        
        self.start_selector.shiftRequested.connect(lambda d: self.shift_selector_idx('start', delta=d))
        self.end_selector.shiftRequested.connect(lambda d: self.shift_selector_idx('end', delta=d))
        self.start_selector.scrollRequested.connect(lambda val: self.shift_selector_idx('start', absolute=val))
        self.end_selector.scrollRequested.connect(lambda val: self.shift_selector_idx('end', absolute=val))
        
        def _update_track_style(is_main: bool):
            act_main = "QPushButton { background-color: #6c8299; color: white; border: none; border-top-left-radius: 4px; border-bottom-left-radius: 4px; font-weight: bold; font-size: 13px; }"
            act_hook = "QPushButton { background-color: #b06a6a; color: white; border: none; border-top-right-radius: 4px; border-bottom-right-radius: 4px; font-weight: bold; font-size: 13px; }"
            inact = "QPushButton { background-color: transparent; color: #666; border: none; font-weight: bold; font-size: 13px; }"
            
            if hasattr(self, 'asr_segments') and self.asr_segments:
                self.indices[self.current_track]['start'] = self.start_idx
                self.indices[self.current_track]['end'] = self.end_idx
                self.indices[self.current_track]['start_page'] = self.ed_manual_start_page.text()
                self.indices[self.current_track]['end_page'] = self.ed_manual_end_page.text()
                
            if is_main:
                self.btn_track_main.setStyleSheet(act_main)
                self.btn_track_hook.setStyleSheet(inact)
                self.current_track = 'main'
                self.start_selector.set_highlight_color("#d79921") 
                self.end_selector.set_highlight_color("#d79921")
            else:
                self.btn_track_main.setStyleSheet(inact)
                self.btn_track_hook.setStyleSheet(act_hook)
                self.current_track = 'hook'
                self.start_selector.set_highlight_color("#b06a6a") 
                self.end_selector.set_highlight_color("#b06a6a")
                
                if self.indices['hook']['start'] == -1:
                    self.indices['hook']['start'] = self.indices['main']['start']
                    self.indices['hook']['end'] = self.indices['main']['end']
                    self.indices['hook']['start_page'] = self.indices['main']['start_page']
                    self.indices['hook']['end_page'] = self.indices['main']['end_page']
                
            if hasattr(self, 'asr_segments') and self.asr_segments:
                self.start_idx = self.indices[self.current_track].get('start', 0)
                self.end_idx = self.indices[self.current_track].get('end', 0)
                
                st_pg = self.indices[self.current_track].get('start_page', '')
                ed_pg = self.indices[self.current_track].get('end_page', '')
                
                if st_pg: self.ed_manual_start_page.setText(st_pg)
                if ed_pg: self.ed_manual_end_page.setText(ed_pg)
                
                self.update_selector_ui()
                
        self.btn_track_main.clicked.connect(lambda: _update_track_style(True))
        self.btn_track_hook.clicked.connect(lambda: _update_track_style(False))
        _update_track_style(True)
        self.btn_enable_hook.toggled.connect(self.wrap_track_toggle.setVisible)

        if self.task_index == 0: self.load_ui_from_cfg()
        self.on_media_src_change(); self.reset_badges()
        self.refresh_preview('start'); self.refresh_preview('end'); self.update_start_button_state()

    def open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            self.cfg = load_cfg()
            self.append_log("[信息] 高级参数已成功保存并热更新入内存。")

    def refresh_nav_buttons(self):
        tot = len(self.main_window.pages)
        self.btn_prev_task.setVisible(self.task_index > 0)
        self.btn_next_task.setVisible(self.task_index < tot - 1)

    def go_prev(self):
        if self.task_index > 0: self.main_window.stacked.setCurrentIndex(self.task_index - 1)
        
    def go_next(self):
        if self.task_index < len(self.main_window.pages) - 1:
            self.main_window.stacked.setCurrentIndex(self.task_index + 1)

    def _update_display(self, ed: QLineEdit, full_path: str):
        if full_path: ed.setText(Path(full_path).name); ed.setToolTip(full_path); ed.setCursorPosition(0)
        else: ed.clear(); ed.setToolTip("")

    def _start_run_timer(self, reset=True):
        if reset or not hasattr(self, '_accumulated_sec'):
            self._accumulated_sec = 0.0
        self._last_tick = _time.time()
        self._update_elapsed_label()
        self._run_timer.start()

    def _stop_run_timer(self):
        self._run_timer.stop()
        if hasattr(self, '_last_tick'):
            self._accumulated_sec += _time.time() - self._last_tick
            self._last_tick = _time.time()
        self._update_elapsed_label()

    def _update_elapsed_label(self):
        if not hasattr(self, '_accumulated_sec'): return
        sec = int(self._accumulated_sec)
        if self._run_timer.isActive():
            sec += int(max(0, _time.time() - self._last_tick))
        h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
        txt = f"耗时: {h}小时{m}分钟{s}秒" if h > 0 else f"耗时: {m}分钟{s}秒"
        self._elapsed_label.setText(txt)

    def append_log(self, s: str): self.log.append(s.rstrip("\n"))
    def warn(self, title: str, msg: str): QMessageBox.warning(self, title, msg)
    def err(self, title: str, msg: str): QMessageBox.critical(self, title, msg)

    def search_keyword(self, side: str, direction: int):
        if not getattr(self, 'asr_segments', None): return
        ed = self.ed_search_start if side == 'start' else self.ed_search_end
        kw = ed.text().strip().lower()
        if not kw: return
        cur_idx = self.start_idx if side == 'start' else self.end_idx
        i = cur_idx + direction
        found = False
        max_idx = len(self.asr_segments)
        while 0 <= i < max_idx:
            if kw in self.asr_segments[i].get("text", "").lower():
                self.shift_selector_idx(side, absolute=i)
                found = True
                break
            i += direction
        if not found:
            self.append_log(f"[{side}] 未找到匹配的关键词: {kw}")

    def shift_selector_idx(self, side: str, delta: int=0, absolute: int=None):
        if not getattr(self, 'asr_segments', None): return
        max_idx = len(self.asr_segments) - 1
        
        if side == 'start':
            new_idx = self.start_idx + delta if absolute is None else absolute
            self.start_idx = max(0, min(max_idx, new_idx))
            if self.end_idx < self.start_idx: 
                self.end_idx = self.start_idx
        else:
            new_idx = self.end_idx + delta if absolute is None else absolute
            self.end_idx = max(self.start_idx, min(max_idx, new_idx))
        
        self.indices[self.current_track]['start'] = self.start_idx
        self.indices[self.current_track]['end'] = self.end_idx
        self.update_selector_ui()

    def update_selector_ui(self):
        if not getattr(self, 'asr_segments', None): return
        self.start_selector.update_labels(self.asr_segments, self.start_idx)
        self.start_selector.set_scroll_value(self.start_idx)
        self.end_selector.update_labels(self.asr_segments, self.end_idx)
        self.end_selector.set_scroll_value(self.end_idx)

    def load_asr_data_for_intercept(self):
        seg_file = Path(WORK_DIR) / "asr" / "asr_segments.json"
        word_file = Path(WORK_DIR) / "asr" / "asr_words.json"
        if not seg_file.exists() or not word_file.exists():
            self.err("截流失败", "找不到底层的 ASR 文本数据，请确认上游脚本执行正常。")
            self.cancel_run()
            return
            
        try:
            self.asr_segments = json.loads(seg_file.read_text(encoding="utf-8"))
            self.asr_words = json.loads(word_file.read_text(encoding="utf-8"))
        except Exception as e:
            self.err("截流失败", f"数据反序列化崩溃: {e}")
            self.cancel_run()
            return
            
        max_val = len(self.asr_segments) - 1
        self.start_selector.set_scroll_range(max_val)
        self.end_selector.set_scroll_range(max_val)
        
        st_pg = self.ed_manual_start_page.text().strip()
        ed_pg = self.ed_manual_end_page.text().strip()
        
        self.indices['main']['start'] = 0
        self.indices['main']['end'] = max_val
        self.indices['main']['start_page'] = st_pg
        self.indices['main']['end_page'] = ed_pg
        
        self.indices['hook']['start'] = -1
        self.indices['hook']['end'] = -1
        self.indices['hook']['start_page'] = ''
        self.indices['hook']['end_page'] = ''
        
        self.start_idx = 0
        self.end_idx = max_val
        
        target_page = st_pg
        ocr_file = Path(WORK_DIR) / "ocr" / "ocr_pages_clean.jsonl"
        if ocr_file.exists() and target_page:
            try:
                for line in ocr_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip(): continue
                    data = json.loads(line)
                    if str(data.get("page", "")) == target_page:
                        raw_text = data.get("text", "")
                        clean_text = re.sub(r'[^\w]', '', raw_text)[:15] 
                        if len(clean_text) >= 4:
                            for i, seg in enumerate(self.asr_segments):
                                if clean_text in re.sub(r'[^\w]', '', seg.get("text", "")):
                                    self.start_idx = i
                                    self.indices['main']['start'] = i
                                    break
                        break
            except: pass
        self.update_selector_ui()

    def slice_and_save_asr_data(self, track='main'):
        if not hasattr(self, 'asr_segments') or not self.asr_segments: return
        st_idx = self.indices[track]['start']
        ed_idx = self.indices[track]['end']
        if st_idx > ed_idx: st_idx, ed_idx = ed_idx, st_idx
        new_segs = self.asr_segments[st_idx : ed_idx + 1]
        if new_segs:
            st_time = new_segs[0]['start']
            ed_time = new_segs[-1]['end']
            new_words = [w for w in self.asr_words if w['start'] >= st_time - 0.1 and w['end'] <= ed_time + 0.1]
        else:
            new_words = []
            
        seg_file = Path(WORK_DIR) / "asr" / "asr_segments.json"
        word_file = Path(WORK_DIR) / "asr" / "asr_words.json"
        seg_file.write_text(json.dumps(new_segs, ensure_ascii=False, indent=2), encoding="utf-8")
        word_file.write_text(json.dumps(new_words, ensure_ascii=False, indent=2), encoding="utf-8")

    def shift_page(self, side: str, delta: int):
        ed = self.ed_manual_start_page if side == 'start' else self.ed_manual_end_page
        try: cur = int((ed.text() or '0').strip() or 0)
        except: cur = 0
        new_page = max(1, cur + int(delta)) if cur > 0 else max(1, 1 + int(delta))
        if self._pdf_full:
            pdf_path = Path(self._pdf_full)
            if pdf_path.exists():
                cnt = preview_pdf_page_count(pdf_path)
                if cnt > 0: new_page = max(1, min(cnt, new_page))
        ed.setText(str(new_page))

    def refresh_preview(self, side: str):
        preview_widget = self.preview_start if side == 'start' else self.preview_end
        status_label = self.lb_start_status if side == 'start' else self.lb_end_status
        ed = self.ed_manual_start_page if side == 'start' else self.ed_manual_end_page
        
        if not self._pdf_full: preview_widget.clear_preview('请先选择 PDF。'); status_label.setText('未选择 PDF'); return
        pdf_path = Path(self._pdf_full)
        if not pdf_path.exists(): preview_widget.clear_preview('找不到当前 PDF。'); status_label.setText('PDF 不存在'); return
            
        txt = ed.text().strip()
        if not txt: preview_widget.clear_preview('请输入页码。'); status_label.setText('请输入页码'); return
        try: page_no = int(txt)
        except: preview_widget.clear_preview('页码无效。'); status_label.setText('页码无效'); return

        page_count = preview_pdf_page_count(pdf_path)
        if page_count <= 0: preview_widget.clear_preview('无法读取 PDF 页数。'); status_label.setText('无法读取 PDF 页数'); return
        if page_no > page_count: preview_widget.clear_preview(f'当前 PDF 共 {page_count} 页。'); status_label.setText(f'页码超出范围'); return

        pixmap = render_pdf_page_pixmap(pdf_path, page_no)
        if pixmap is None or pixmap.isNull(): preview_widget.clear_preview('预览生成失败。'); status_label.setText(f'第 {page_no} 页预览失败'); return

        preview_widget.set_preview(pixmap, page_no, page_count)
        if side == 'start': preview_widget.set_box_ratio(self._manual_start_box_ratio)
        else: preview_widget.set_box_ratio(self._manual_end_box_ratio)
        preview_widget.set_locked(self._manual_controls_locked)
        status_label.setText(f'预览: 第 {page_no} / {page_count} 页')

    def on_manual_start_box_ratio_changed(self, ratio: float):
        if self._manual_controls_locked: return
        self._manual_start_box_ratio = max(0.0, min(1.0, float(ratio))); self.refresh_preview('start')

    def on_manual_end_box_ratio_changed(self, ratio: float):
        if self._manual_controls_locked: return
        self._manual_end_box_ratio = max(0.0, min(1.0, float(ratio))); self.refresh_preview('end')

    def validate_manual_pages(self, show_message: bool = True) -> Optional[tuple[int, int]]:
        st_txt = self.ed_manual_start_page.text().strip(); ed_txt = self.ed_manual_end_page.text().strip()
        if not st_txt or not ed_txt:
            if show_message: self.warn('缺少页码', '请同时输入起始页和结束页。')
            return None
        try: sp = int(st_txt); ep = int(ed_txt)
        except:
            if show_message: self.warn('页码无效', '页码必须为正整数数字。')
            return None
        if sp <= 0 or ep <= 0:
            if show_message: self.warn('页码无效', '页码必须大于 0。')
            return None
        if ep < sp:
            if show_message: self.warn('逻辑错误', '结束页不能早于起始页。')
            return None
        return sp, ep

    def set_manual_controls_locked(self, locked: bool):
        self._manual_controls_locked = bool(locked)
        for name in ['ed_manual_start_page', 'ed_manual_end_page', 
                     'ed_search_start', 'ed_search_end',
                     'btn_search_start_prev', 'btn_search_start_next',
                     'btn_search_end_prev', 'btn_search_end_next']:
            if hasattr(self, name): getattr(self, name).setEnabled(not locked)
        self.preview_start.set_locked(bool(locked)); self.preview_end.set_locked(bool(locked))
        
        self.start_selector.setEnabled(not locked)
        self.end_selector.setEnabled(not locked)
        self.update_start_button_state()

    def update_start_button_state(self):
        can_start = (not getattr(self, 'is_ready', False)) and (not getattr(self, 'is_running', False))
        self.btn_start.setEnabled(bool(can_start))

    def pick_pdf(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择PDF文件", str(APP_DIR), "PDF (*.pdf);;所有文件 (*.*)")
        if f: self._pdf_full = f; self._update_display(self.ed_pdf, f); self.refresh_preview('start'); self.refresh_preview('end')

    def pick_media(self):
        src = self.cb_media_src.currentIndex()
        if src == 0:
            f, _ = QFileDialog.getOpenFileName(self, "选择音频文件", str(APP_DIR), "音频 (*.wav *.mp3 *.m4a *.aac);;所有文件 (*.*)")
            if f: self._audio_full = f; self._update_display(self.ed_media, f); self.sync_output_path(force=True)
        else:
            f, _ = QFileDialog.getOpenFileName(self, "选择视频文件", str(APP_DIR), "视频 (*.mp4 *.mkv *.mov *.webm);;所有文件 (*.*)")
            if f: self._video_full = f; self._update_display(self.ed_media, f); self.sync_output_path(force=True)

    def pick_out_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "选择输出保存目录", str(APP_DIR))
        if folder: self.sync_output_path(force=True, out_dir=Path(folder))

    def on_media_src_change(self):
        src = self.cb_media_src.currentIndex()
        if src == 0: self.lbl_media.setText("音频:"); self._update_display(self.ed_media, self._audio_full)
        else: self.lbl_media.setText("视频:"); self._update_display(self.ed_media, self._video_full)
        if self._current_media_path(): self.sync_output_path(force=True)
        else: self.sync_output_path(only_if_default=True)

    def _current_media_path(self) -> str:
        return self._video_full if self.cb_media_src.currentIndex() == 1 else self._audio_full
    
    def sync_output_path(self, force: bool = False, out_dir: Optional[Path] = None, only_if_default: bool = False):
        if out_dir: self._out_dir_full = str(out_dir.resolve())
        elif not getattr(self, '_out_dir_full', ''): self._out_dir_full = str((APP_DIR / "outputs").resolve())

        media = self._current_media_path()
        desired = f"{Path(media).stem}.mp4" if media else self._out_name_part
        if not desired: desired = "output.mp4"

        cur_name = self._out_name_part.lower()
        if force or (only_if_default and (not cur_name or cur_name in {"final.mp4", "output.mp4"})) or not cur_name:
            self._out_name_part = desired
            
        full_out = Path(self._out_dir_full) / self._out_name_part
        self.ed_out.setText(self._out_name_part); self.ed_out.setToolTip(str(full_out)); self.ed_out.setCursorPosition(0)

    def load_ui_from_cfg(self):
        cfg = self.cfg; paths = cfg.get("paths", {}) or {}; runtime = cfg.get("runtime", {}) or {}
        asr = cfg.get("asr", {}) or {}; align = cfg.get("align", {}) or {}; video = cfg.get("video", {}) or {}

        self.cb_device.setCurrentText(str(runtime.get("device", "auto")))
        
        backend_val = str(asr.get("backend", "whisper(medium)")).lower()
        if backend_val == "whisper":
            model_val = str((asr.get("whisper", {}) or {}).get("model", "medium"))
            backend_val = f"whisper({model_val})"
        elif backend_val == "funasr":
            backend_val = "whisper(medium)"
            
        self.cb_asr.setCurrentText(backend_val)
        
        self._pdf_full = str(paths.get("book_pdf", ""))
        self._audio_full = str(paths.get("audio_in", ""))
        self._video_full = str(paths.get("video_in", ""))
        self._update_display(self.ed_pdf, self._pdf_full)

        fv = str(paths.get("final_video", "outputs/final.mp4")); fv_abs = _absify(fv)
        self._out_dir_full = str(fv_abs.parent); self._out_name_part = fv_abs.name; self.sync_output_path(force=True)

        sp = int(align.get('start_page', 0) or 0); ep = int(align.get('end_page', 0) or 0)
        if sp > 0: self.ed_manual_start_page.setText(str(sp))
        if ep > 0: self.ed_manual_end_page.setText(str(ep))
        
        try: self._manual_start_box_ratio = max(0.0, min(1.0, float(video.get('manual_start_box_ratio', 0.0))))
        except: self._manual_start_box_ratio = 0.0
        try: self._manual_end_box_ratio = max(0.0, min(1.0, float(video.get('manual_end_box_ratio', 0.0))))
        except: self._manual_end_box_ratio = 0.0
        
        if self._audio_full and not self._video_full: self.cb_media_src.setCurrentIndex(0)
        else: self.cb_media_src.setCurrentIndex(1)

    def save_config_from_ui(self) -> bool:
        try:
            needs_page_check = (self._intercept_phase == 2) or (not self.btn_manual_start.isChecked())
            sp, ep = 0, 0
            if needs_page_check:
                pages = self.validate_manual_pages(show_message=True)
                if not pages: return False
                sp, ep = pages
            else:
                pages = self.validate_manual_pages(show_message=False)
                if pages: sp, ep = pages
                
            cfg = self.cfg or {}
            for k in ["runtime", "asr", "paths", "video", "align"]:
                if k not in cfg or not isinstance(cfg.get(k), dict):
                    cfg[k] = {}
                    
            cfg["runtime"]["device"] = self.cb_device.currentText()
            cfg["asr"]["backend"] = self.cb_asr.currentText()
            cfg["paths"]["book_pdf"] = self._pdf_full.replace("\\", "/") if self._pdf_full else ""
            
            if self.cb_media_src.currentIndex() == 1:
                cfg["paths"]["video_in"] = self._video_full.replace("\\", "/") if self._video_full else ""
                cfg["paths"]["audio_in"] = self._video_full.replace("\\", "/") if self._video_full else ""
            else:
                cfg["paths"]["video_in"] = ""
                cfg["paths"]["audio_in"] = self._audio_full.replace("\\", "/") if self._audio_full else ""
                
            cfg["paths"]["audio_wav"] = "inputs/audio.wav"
            
            if self._out_dir_full and self._out_name_part:
                full_out = str(Path(self._out_dir_full) / self._out_name_part)
                cfg["paths"]["final_video"] = full_out.replace("\\", "/")
            
            cfg['align']['start_page'] = sp
            cfg['align']['end_page'] = ep
            cfg['align']['manual_start_page_required'] = True
            cfg['video']['manual_start_box_enabled'] = True
            cfg['video']['manual_start_box_ratio'] = float(self._manual_start_box_ratio)
            cfg['video']['manual_end_box_ratio'] = float(self._manual_end_box_ratio)
            
            save_cfg(cfg); self.cfg = cfg; return True
        except Exception as e:
            self.warn("参数保存失败", f"发生了底层拦截错误：{e}")
            return False

    def reset_badges(self):
        for k, _ in self.step_order: self.badges[k].set_gray()
        
    def reset_badges_from(self, start_key: str):
        flag = False
        for k, _ in self.step_order:
            if k == start_key: flag = True
            if flag and k in self.badges:
                self.badges[k].set_gray()

    def set_badge_done(self, key: str):
        if key in self.badges: self.badges[key].set_green()
    def set_badge_fail(self, key: str):
        if key in self.badges: self.badges[key].set_red()
    def set_badge_yellow(self, key: str):
        if key in self.badges: self.badges[key].set_yellow()

    def make_py_cmd(self, title: str, rel_script: str, step_key: str) -> Cmd:
        workdir = str(APP_DIR)
        if IS_FROZEN: return Cmd(title, sys.executable, ["--runpy", rel_script], workdir, step_key)
        try: exe = Path(sys.executable).resolve(); py = str(exe)
        except: py = sys.executable
        return Cmd(title, py, ["-u", str(Path(__file__).resolve()), "--runpy", rel_script], workdir, step_key)

    def on_start_clicked(self):
        if self.is_running: return
        
        needs_page_check = (self._intercept_phase == 2) or (not self.btn_manual_start.isChecked())
        if needs_page_check:
            if not self.validate_manual_pages(show_message=True): return
            
        full_out = str(Path(self._out_dir_full) / self._out_name_part)
        if not full_out: self.warn("错误", "请配置输出保存目录。"); return
        
        self.is_ready = True
        
        if self._intercept_phase == 2:
            if self.btn_manual_start.isChecked() and hasattr(self, 'asr_segments') and self.asr_segments:
                self.indices[self.current_track]['start'] = self.start_idx
                self.indices[self.current_track]['end'] = self.end_idx
                self.indices[self.current_track]['start_page'] = self.ed_manual_start_page.text()
                self.indices[self.current_track]['end_page'] = self.ed_manual_end_page.text()

                if self.btn_enable_hook.isChecked() and self.indices['hook']['start'] == -1:
                    self.indices['hook']['start'] = self.indices['main']['start']
                    self.indices['hook']['end'] = self.indices['main']['end']
                    self.indices['hook']['start_page'] = self.indices['main']['start_page']
                    self.indices['hook']['end_page'] = self.indices['main']['end_page']

            self._render_steps = ['generate_hook', 'concat'] if self.btn_enable_hook.isChecked() else ['main']
            if self.btn_enable_hook.isChecked():
                self._render_steps = ['main', 'generate_hook', 'concat']
                
            self._current_render_step_idx = 0
            self._start_run_timer(reset=False)
            self.btn_start.setEnabled(False)
            self.set_manual_controls_locked(True) 
            self.execute_render_step()
        else:
            self.btn_start.setText("等待执行中...")
            self.btn_start.setEnabled(False)
            self.btn_cancel.setEnabled(True)
            self.set_manual_controls_locked(True)
            self.main_window.check_queue()

    def execute_render_step(self):
        if self._current_render_step_idx >= len(self._render_steps):
            self._finish_task_ui()
            return
            
        step = self._render_steps[self._current_render_step_idx]
        
        if step == 'generate_hook':
            self.generate_hook_video()
            return
        elif step == 'concat':
            self.concat_videos()
            return
            
        self.btn_start.setText("正在渲染 (视频正片)...")
        self.append_log("\n========== 正在执行 视频正片 渲染 ==========")
        
        if self.btn_manual_start.isChecked():
            self.slice_and_save_asr_data(track='main')
        
        out_dir = Path(self._out_dir_full)
        cfg = load_cfg()
        
        if self.btn_manual_start.isChecked():
            st_pg = self.indices['main'].get('start_page', '')
            ed_pg = self.indices['main'].get('end_page', '')
        else:
            st_pg = self.ed_manual_start_page.text().strip()
            ed_pg = self.ed_manual_end_page.text().strip()
            
        try: cfg['align']['start_page'] = int(st_pg) if st_pg else 1
        except: pass
        try: cfg['align']['end_page'] = int(ed_pg) if ed_pg else 1
        except: pass
        
        if len(self._render_steps) > 1:
            self._temp_main_file = str(out_dir / "main_temp.mp4")
            cfg['paths']['final_video'] = self._temp_main_file.replace('\\', '/')
        else:
            cfg['paths']['final_video'] = str(out_dir / self._out_name_part).replace('\\', '/')
        save_cfg(cfg)
        self.cfg = cfg
        
        self.queue = self.build_queue_phase2()
        self.step_index = 0
        
        self.reset_badges_from("extract")
        self.progress.setValue(0); self.step_progress.setValue(0)
        self.lbl_step_pct.setText("0.00%")
        
        self.run_next()

    def start_task(self):
        self.is_ready = False
        self.is_running = True
        
        self.btn_start.setText("正在执行上半段流程...")
        self.reset_badges()
        self.sync_output_path(only_if_default=True)
        
        self._intercept_phase = 1 if self.btn_manual_start.isChecked() else 0
        
        if not self.save_config_from_ui():
            self.cancel_run(); return
        
        q = self.build_queue_phase1() if self._intercept_phase == 1 else self.build_queue_all()
        if not q: self.cancel_run(); return
        
        self.queue = q; self.step_index = 0
        self.progress.setValue(0); self.step_progress.setValue(0)
        self.lbl_step_pct.setText("0.00%")
        self.append_log(f"========== 任务 {self.task_index + 1} 启动 ==========")
        self._start_run_timer(reset=True)
        self.run_next()

    def run_next(self):
        if self.step_index >= len(self.queue):
            if self._intercept_phase == 1:
                self.append_log("========== 第一阶段预处理完成，等待人工介入 ==========")
                self.is_running = False
                self.proc = None
                self._stop_run_timer()
                
                self.load_asr_data_for_intercept()
                self._intercept_phase = 2
                
                self.btn_start.setText("确认截流继续渲染")
                self.btn_start.setStyleSheet("""
                    QPushButton { background-color: #6c8299; border: 1px solid #5a6e82; border-radius: 0px; padding: 6px 12px; color: #ffffff; font-weight: bold; }
                    QPushButton:hover { background-color: #5b7188; }
                    QPushButton:pressed { background-color: #4a6077; }
                """)
                self.btn_start.setEnabled(True)
                self.btn_cancel.setEnabled(True)
                
                self.set_manual_controls_locked(False)
                self.main_window._global_running = False
                return
            elif self._intercept_phase == 2:
                self._current_render_step_idx += 1
                self.execute_render_step()
                return
            else:
                self._finish_task_ui()
                return

        cmd = self.queue[self.step_index]
        self.append_log(f"\n--- [{self.step_index+1}/{len(self.queue)}] {cmd.title} ---")
        self._cur_step_pct = 0.0; self._update_progress_bar()

        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(cmd.workdir); self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_read_output); self.proc.finished.connect(self.on_finished)
        self.proc.errorOccurred.connect(self.on_process_error)
        self.proc.start(cmd.program, cmd.args)

    def on_process_error(self, error):
        if self.is_running:
            self.append_log(f"\n[严重警告] 核心引擎 QProcess 启动被拒绝或崩溃！系统错误信号: {error}")
            self.append_log("可能是因为输入文件为空、或者 Python 环境路径断裂。正在强制重置。")
            self.on_finished(-1, None)

    def generate_hook_video(self):
        self.append_log("\n========== 正在生成 高能预放 (直出模式) ==========")
        self.btn_start.setText("正在生成预放...")
        self.set_badge_yellow("merge")
        
        out_dir = Path(self._out_dir_full)
        self._temp_hook_file = str(out_dir / "hook_temp.mp4")
        
        main_st = self.asr_segments[self.indices['main']['start']]['start']
        hook_st = self.asr_segments[self.indices['hook']['start']]['start']
        hook_ed = self.asr_segments[self.indices['hook']['end']]['end']
        hook_dur = max(0.1, hook_ed - hook_st)
        
        def format_srt_time(seconds):
            h = int(seconds // 3600)
            m = int((seconds % 3600) // 60)
            s = int(seconds % 60)
            ms = int((seconds - int(seconds)) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        srt_lines = []
        hook_segs = self.asr_segments[self.indices['hook']['start'] : self.indices['hook']['end'] + 1]
        for i, seg in enumerate(hook_segs):
            rel_st = max(0.0, seg['start'] - hook_st)
            rel_ed = max(0.0, seg['end'] - hook_st)
            text = seg['text'].strip()
            srt_lines.append(str(i+1))
            srt_lines.append(f"{format_srt_time(rel_st)} --> {format_srt_time(rel_ed)}")
            srt_lines.append(text)
            srt_lines.append("")
            
        srt_path = WORK_DIR / "hook.srt"
        srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
        
        cfg = self.cfg
        width = cfg.get("video", {}).get("width", 1080)
        height = cfg.get("video", {}).get("height", 1920)
        fps = cfg.get("video", {}).get("fps", 30)
        
        audio_in = str(APP_DIR / "inputs" / "audio.wav")
        
        fade_out_st = max(0.0, hook_dur - 0.5)

        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(WORK_DIR))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_read_output)
        self.proc.finished.connect(self.on_hook_generated)
        self.proc.errorOccurred.connect(self.on_process_error)
        
        cmd = "ffmpeg"
        args = [
            "-y",
            "-f", "lavfi", "-i", f"color=c=#1e1e1e:s={width}x{height}:r={fps}:d={hook_dur:.3f}",
            "-ss", f"{hook_st:.3f}", "-t", f"{hook_dur:.3f}", "-i", audio_in,
            "-filter_complex",
            f"[0:v]subtitles=hook.srt:force_style='FontName=Microsoft YaHei,FontSize=48,PrimaryColour=&Hc0c0c0&,Alignment=5',fade=t=out:st={fade_out_st:.3f}:d=0.5,tpad=stop_duration=0.5:color=black[v];"
            f"[1:a]afade=t=out:st={fade_out_st:.3f}:d=0.5,apad=pad_dur=0.5[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p",                
            "-c:a", "aac", "-b:a", "192k", 
            "-video_track_timescale", "90000",    
            self._temp_hook_file
        ]
        self.proc.start(cmd, args)

    def on_hook_generated(self, code, status):
        if code == 0:
            self.append_log("========== 预放生成成功 ==========")
        else:
            self.append_log(f"========== 预放生成失败 (FFmpeg Code: {code}) ==========")
        self._current_render_step_idx += 1
        self.execute_render_step()

    def concat_videos(self):
        self.append_log("\n========== 正在物理合并 预放 + 正片 ==========")
        self.btn_start.setText("正在执行反时间戳断层缝合...")
        self.set_badge_yellow("merge")
        
        out_dir = Path(self._out_dir_full)
        final_file = str(out_dir / self._out_name_part)
        list_file = out_dir / "concat_list.txt"
        
        hook_file = getattr(self, '_temp_hook_file', '')
        main_file = getattr(self, '_temp_main_file', '')
        
        if not (hook_file and Path(hook_file).exists() and main_file and Path(main_file).exists()):
            self.append_log("[错误] 找不到拼接源文件，已跳过合成。")
            self.on_concat_finished(-1, None)
            return
            
        lines = [f"file '{Path(hook_file).name}'", f"file '{Path(main_file).name}'"]
        list_file.write_text("\n".join(lines), encoding='utf-8')
        
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_read_output)
        self.proc.finished.connect(self.on_concat_finished)
        self.proc.errorOccurred.connect(self.on_process_error)
        
        cmd = "ffmpeg"
        args = [
            "-y",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-i", hook_file,
            "-i", main_file,
            "-filter_complex",
            "[1:a]asetpts=PTS-STARTPTS[a1];[2:a]asetpts=PTS-STARTPTS[a2];[a1][a2]concat=n=2:v=0:a=1[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            final_file
        ]
        self.proc.start(cmd, args)
        
    def on_concat_finished(self, code, status):
        if code == 0:
            self.append_log("========== 过渡与拼接完成 ==========")
            try:
                Path(self._temp_hook_file).unlink(missing_ok=True)
                Path(self._temp_main_file).unlink(missing_ok=True)
                (Path(self._out_dir_full) / "concat_list.txt").unlink(missing_ok=True)
            except: pass
        else:
            self.append_log(f"========== 拼接失败 (FFmpeg Code: {code}) ==========")
        self._current_render_step_idx += 1
        self.execute_render_step()

    def _finish_task_ui(self):
        self.append_log(f"\n========== 任务 {self.task_index + 1} 已全部成功完成 ==========")
        self.progress.setValue(10000); self.step_progress.setValue(10000)
        self.lbl_step_pct.setText("100.00%")
        self.btn_cancel.setEnabled(False); self.proc = None
        
        self.is_running = False
        self.is_ready = False
        self._intercept_phase = 0
        
        self.btn_start.setText(self._default_btn_text)
        self.btn_start.setStyleSheet("")
        self.set_manual_controls_locked(False)
        self.update_start_button_state(); self._stop_run_timer()
        
        for k in ["index", "classify", "align", "render", "merge"]:
            self.set_badge_done(k)
        
        cfg = load_cfg()
        cfg['paths']['final_video'] = str(Path(self._out_dir_full) / self._out_name_part).replace('\\', '/')
        save_cfg(cfg); self.cfg = cfg
        self.main_window.on_task_completed()

    def _update_progress_bar(self):
        total = max(1, len(self.queue))
        local = max(0.0, min(100.0, float(getattr(self, "_cur_step_pct", 0.0))))
        global_pct = max(0.0, min(100.0, (float(self.step_index) + local / 100.0) / float(total) * 100.0))
        self.progress.setValue(int(round(global_pct * 100.0)))
        self.step_progress.setValue(int(round(local * 100.0)))
        self.lbl_step_pct.setText(f"{local:.2f}%")
        title = self.queue[self.step_index].title if self.queue and 0 <= self.step_index < len(self.queue) else ""
        self.progress.setFormat(f"{global_pct:.2f}% ({title})")

    def _decode_output(self, raw_bytes: bytes) -> str:
        for enc in ["utf-8", "gbk", "cp936"]:
            try:
                return raw_bytes.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw_bytes.decode("utf-8", errors="replace")

    def on_read_output(self):
        if not self.proc: return
        text_data = self._decode_output(bytes(self.proc.readAllStandardOutput()))
        for line in text_data.splitlines(True):
            s = line.strip()
            if s.startswith("frame="):
                self.append_log(f"[FFmpeg Rendering] {s}")
                continue
            if s.startswith("@@PROGRESS@@"):
                try: self._cur_step_pct = float(json.loads(s[12:]).get("pct", 0.0)); self._update_progress_bar(); continue
                except: pass
            m = re.search(r"(\d+)\s*/\s*(\d+)", s)
            if ("进度" in s or s.startswith("[INFO] embed") or s.startswith("[INFO] DP")) and m:
                a, b = float(m.group(1)), float(m.group(2))
                if b > 0: self._cur_step_pct = (a / b) * 100.0; self._update_progress_bar(); continue
            self.append_log(line)

    def on_finished(self, code: int, status):
        if self.step_index >= len(self.queue): return
        cmd = self.queue[self.step_index]
        if code != 0:
            self.append_log(f"[异常] 步骤执行失败，退出代码：{code}")
            self.set_badge_fail(cmd.step_key)
            
            self.is_running = False
            self.is_ready = False
            self.proc = None
            self._intercept_phase = 0
            
            self.btn_cancel.setEnabled(False)
            self.btn_start.setText(self._default_btn_text)
            self.btn_start.setStyleSheet("")
            self.set_manual_controls_locked(False)
            self.update_start_button_state()
            self._stop_run_timer()
            self.main_window.on_task_completed() 
            return
            
        self.set_badge_done(cmd.step_key)
        self.step_index += 1; self.run_next()

    def cancel_run(self):
        was_running = self.is_running
        if self.proc:
            self.append_log("[警报] 用户请求终止任务..."); self.proc.kill(); self.proc = None
        self.step_index = 0; self.queue = []
        self.is_ready = False; self.is_running = False
        self._intercept_phase = 0
        self.btn_cancel.setEnabled(False); self.progress.setValue(0); self.step_progress.setValue(0)
        self.lbl_step_pct.setText("0.00%")
        self.btn_start.setText(self._default_btn_text)
        self.btn_start.setStyleSheet("")
        self.set_manual_controls_locked(False); self.update_start_button_state(); self._stop_run_timer()
        if was_running: self.main_window.on_task_completed()

    def build_queue_all(self) -> Optional[List[Cmd]]:
        q1 = self.build_queue_phase1()
        q2 = self.build_queue_phase2()
        return q1 + q2 if q1 and q2 else None

    def build_queue_phase1(self) -> Optional[List[Cmd]]:
        cfg = load_cfg() or {}
        paths = cfg.get("paths", {}) or {}
        pdf = str(paths.get("book_pdf", "")).strip()
        if not pdf or not Path(pdf).is_file(): 
            self.warn("错误", f"PDF文件路径无效或未选择：{pdf}")
            return None
        scripts = {"audio": "src/00_audio.py", "asr": "src/03_asr.py"}
        for key, path_str in scripts.items():
            if not (APP_DIR / path_str).is_file(): 
                self.warn("错误", f"缺失关键核心脚本：{path_str}")
                return None
        q: List[Cmd] = []
        media_in = self._video_full.strip() if self.cb_media_src.currentIndex() == 1 else self._audio_full.strip()
        if not media_in or not Path(media_in).is_file(): 
            self.warn("错误", "无法找到指定的音视频素材。")
            return None
            
        q.append(self.make_py_cmd("音频预处理", scripts["audio"], "audio"))
        q.append(self.make_py_cmd("语音转写(ASR)", scripts["asr"], "asr"))
        return q

    def build_queue_phase2(self) -> Optional[List[Cmd]]:
        scripts = {"extract": "src/01_render.py", "ocr": "src/02_ocr.py", "index": "src/04_index.py", "classify": "src/05_classify.py", "align": "src/06_align_pages.py", "render": "src/07_render.py", "merge": "src/08_merge.py"}
        for key, path_str in scripts.items():
            if not (APP_DIR / path_str).is_file(): 
                self.warn("错误", f"缺失关键核心脚本：{path_str}")
                return None
        q: List[Cmd] = []
        q.append(self.make_py_cmd("页面提取", scripts["extract"], "extract"))
        q.append(self.make_py_cmd("文字识别(OCR)", scripts["ocr"], "ocr"))
        q.append(self.make_py_cmd("建立语料索引", scripts["index"], "index"))
        q.append(self.make_py_cmd("内容语义判读", scripts["classify"], "classify"))
        q.append(self.make_py_cmd("音视频对齐", scripts["align"], "align"))
        q.append(self.make_py_cmd("视频序列渲染", scripts["render"], "render"))
        q.append(self.make_py_cmd("媒体合成(主轨)", scripts["merge"], "merge"))
        return q

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("渊雷视频自动合成")
        self.resize(1280, 760)
        self.setStyleSheet(GLOBAL_STYLE)

        screen_geo = QApplication.primaryScreen().availableGeometry()
        x = screen_geo.x() + (screen_geo.width() - self.width()) // 2
        y = screen_geo.y() + (screen_geo.height() - self.height()) // 2
        self.move(max(0, x), max(0, y - 16))

        self.stacked = QStackedWidget()
        self.setCentralWidget(self.stacked)
        self.pages: List[TaskPage] = []
        self._global_running = False
        
        self.add_new_task_page()

    def add_new_task_page(self, prev_page: Optional[TaskPage] = None):
        idx = len(self.pages)
        page = TaskPage(self, idx)
        
        if prev_page:
            page._pdf_full = prev_page._pdf_full
            page._update_display(page.ed_pdf, page._pdf_full)
            page.cb_device.setCurrentIndex(prev_page.cb_device.currentIndex())
            page.cb_asr.setCurrentIndex(prev_page.cb_asr.currentIndex())
            
            end_val = prev_page.ed_manual_end_page.text()
            page.ed_manual_start_page.setText(end_val)
            page.ed_manual_end_page.setText(end_val)
            
            page._audio_full = ""
            page._video_full = ""
            page._update_display(page.ed_media, "")
            page.sync_output_path(force=True)
            page.refresh_preview('start'); page.refresh_preview('end')
            
        self.pages.append(page)
        self.stacked.addWidget(page)
        
        for p in self.pages:
            p.refresh_nav_buttons()
            
        self.stacked.setCurrentWidget(page)

    def check_queue(self):
        if self._global_running: return
        for page in self.pages:
            if getattr(page, 'is_ready', False):
                self._global_running = True
                page.start_task()
                break

    def on_task_completed(self):
        self._global_running = False
        self.check_queue()

def run_py_relative(rel_script: str):
    sp = script_path(rel_script)
    sys.argv = [str(sp)]
    try:
        runpy.run_path(str(sp), run_name="__main__")
        sys.exit(0)
    except SystemExit as e:
        sys.exit(e.code if e.code is not None else 0)
    except Exception as e:
        print(f"[Fatal] 核心子脚本运行崩溃: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def main():
    try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("yuanlei.bookvideo.gui")
    except: pass
    
    app = QApplication(sys.argv)
    target_icon = APP_DIR / "ui" / "assets" / "yuanlei.ico"
    if not target_icon.exists(): target_icon = Path(resource_path("ui/assets/yuanlei.ico"))
    
    w = MainWindow()
    if target_icon.exists(): w.setWindowIcon(QIcon(str(target_icon)))
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--runpy" in sys.argv:
        idx = sys.argv.index("--runpy")
        run_py_relative(sys.argv[idx + 1])
    else:
        main()