# -*- coding: utf-8 -*-
"""
kurdish_overlay.py - shows a Kurdish (Sorani) translation on top of game text.

How it works:
  1. You drag a box around the part of the screen that shows game text
     (subtitles, message boxes, button prompts).
  2. Every half second the program reads that box with OCR.
  3. New English text is translated to Kurdish and drawn on top of the box.
     The overlay is click-through, so it never gets in the way of the game.

Run:  python kurdish_overlay.py        (or double-click run.bat)
"""
import os
import sys

# Make Qt use real screen pixels, so the boxes line up with the screen capture.
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")

import html
import time

import numpy as np
from PySide6.QtCore import QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QTextDocument, QTextOption
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from kurdish_core import (
    Ocr,
    RegionTracker,
    TranslationError,
    Translator,
    load_config,
    process_frame,
    save_config,
)

FONT_FAMILIES = ["Segoe UI", "Tahoma", "Arial", "Noto Naskh Arabic", "DejaVu Sans"]
PAD = 8


def exclude_from_capture(hwnd) -> bool:
    """Windows 10 (2004+): hide our window from screen capture, so the OCR keeps
    seeing the original game text even while our overlay covers it."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        WDA_EXCLUDEFROMCAPTURE = 0x11
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(int(hwnd), WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def make_doc(text: str, font: QFont, width: float, color: str = "#ffffff") -> QTextDocument:
    doc = QTextDocument()
    doc.setDefaultFont(font)
    opt = QTextOption()
    opt.setAlignment(Qt.AlignmentFlag.AlignHCenter)
    opt.setTextDirection(Qt.LayoutDirection.RightToLeft)
    opt.setWrapMode(QTextOption.WrapMode.WordWrap)
    doc.setDefaultTextOption(opt)
    doc.setHtml(
        f'<p dir="rtl" align="center" style="margin:0; color:{color};">'
        + html.escape(text)
        + "</p>"
    )
    doc.setTextWidth(width)
    return doc


def make_font(px: int) -> QFont:
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPixelSize(px)
    font.setBold(True)
    return font


def fit_doc(text: str, width: float, height: float, max_px: int, min_px: int = 11) -> QTextDocument:
    """Largest font size at which the whole text fits inside width x height."""
    doc = None
    for px in range(max_px, min_px - 1, -1):
        doc = make_doc(text, make_font(px), width)
        if doc.size().height() <= height:
            break
    return doc


# ----------------------------------------------------------------- the overlay

class SubtitleOverlay(QWidget):
    """Click-through, always-on-top box that shows the Kurdish text."""

    def __init__(self, opacity: float = 0.85, font_px: int = 30):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.opacity = opacity
        self.font_px = font_px  # biggest allowed font size (text only shrinks if it does not fit)
        self.text = ""
        self.base_rect = QRect()
        self.cover = None
        self.excluded = exclude_from_capture(self.winId())

    def show_text(self, text: str, rect: QRect, cover: QRect | None = None) -> None:
        """rect = the allowed area. cover = where the original English text is:
        when given, the dark box only grows as big as needed to hide that text."""
        self.text = text
        self.base_rect = rect
        self.cover = cover
        self.relayout()
        self.show()
        self.raise_()
        self.update()

    def relayout(self) -> None:
        if not self.text:
            return
        rect = self.base_rect
        if self.cover is not None:
            c = self.cover
            w = min(rect.width(), max(c.width() + 5 * PAD, 240))
            doc = make_doc(self.text, make_font(self.font_px), w - 2 * PAD)
            h = int(doc.size().height()) + 2 * PAD
            h = min(rect.height(), max(h, c.height() + 2 * PAD))
            box = QRect(0, 0, w, h)
            box.moveCenter(c.center())
            x = min(max(box.x(), rect.x()), rect.right() - w + 1)
            y = min(max(box.y(), rect.y()), rect.bottom() - h + 1)
            rect = QRect(x, y, w, h)
        self.setGeometry(rect)

    def paintEvent(self, _event):
        if not self.text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, int(255 * self.opacity)))
        p.drawRoundedRect(self.rect(), 10, 10)
        w = self.width() - 2 * PAD
        h = self.height() - 2 * PAD
        doc = fit_doc(self.text, w, h, max_px=max(12, self.font_px))
        top = PAD + max(0.0, (h - doc.size().height()) / 2)
        # thin black outline, so the text stays easy to read even on a light picture
        outline = make_doc(self.text, doc.defaultFont(), w, "#000000")
        for dx, dy in ((1.5, 1.5), (-1.5, -1.5), (1.5, -1.5), (-1.5, 1.5)):
            p.save()
            p.translate(PAD + dx, top + dy)
            outline.drawContents(p)
            p.restore()
        p.translate(PAD, top)
        doc.drawContents(p)
        p.end()


# --------------------------------------------------------------- region picker

class RegionPicker(QWidget):
    """Full-screen dimmed layer: drag a rectangle around the game text."""

    picked = Signal(QRect)
    cancelled = Signal()

    def __init__(self):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(QGuiApplication.primaryScreen().virtualGeometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.origin = None
        self.current = None

    def start(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 90))
        if self.origin and self.current:
            r = QRect(self.origin, self.current).normalized()
            p.fillRect(r, QColor(255, 255, 255, 40))
            p.setPen(QColor(255, 80, 80))
            p.drawRect(r)
        p.setPen(QColor(255, 255, 255))
        p.setFont(QFont("Segoe UI", 16))
        p.drawText(30, 50, "Drag a box around the game text  -  Esc = cancel")
        p.end()

    def mousePressEvent(self, e):
        self.origin = e.position().toPoint()
        self.current = self.origin
        self.update()

    def mouseMoveEvent(self, e):
        if self.origin:
            self.current = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e):
        if not self.origin:
            return
        r = QRect(self.origin, e.position().toPoint()).normalized()
        self.origin = self.current = None
        self.hide()
        if r.width() > 30 and r.height() > 15:
            self.picked.emit(r.translated(self.geometry().topLeft()))
        else:
            self.cancelled.emit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.origin = self.current = None
            self.hide()
            self.cancelled.emit()


# ---------------------------------------------------------------------- worker

class Worker(QThread):
    result = Signal(int, str, str, str, str, object)  # region, action, english, kurdish, provider, box
    status = Signal(str)
    detail = Signal(str)

    def __init__(self, regions: list, cfg: dict):
        super().__init__()
        self.regions = regions
        self.cfg = cfg
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        import mss
        from PIL import Image

        try:
            self.status.emit("ئامادەکردنی OCR... (یەکەم جار کەمێک دەخایەنێت)")
            ocr = Ocr(self.cfg["min_confidence"])
            translator = Translator(self.cfg["source_lang"], self.cfg["target_lang"])
        except Exception as exc:  # noqa: BLE001
            self.status.emit(f"هەڵە لە دەستپێکردن: {exc}")
            return
        trackers = [RegionTracker() for _ in self.regions]
        fails = [0] * len(self.regions)
        blocked_until = [0.0] * len(self.regions)
        self.status.emit("کاردەکات")
        with (getattr(mss, "MSS", None) or mss.mss)() as sct:
            while not self._stop:
                started = time.time()
                slow = 0.0
                ocr.subtitle_only = bool(self.cfg.get("subtitle_only", True))
                for i, r in enumerate(self.regions):
                    if self._stop:
                        break
                    if time.time() < blocked_until[i]:
                        continue  # resting after a failed translation
                    try:
                        shot = sct.grab(
                            {"left": r["x"], "top": r["y"], "width": r["w"], "height": r["h"]}
                        )
                        rgb = np.asarray(Image.frombytes("RGB", shot.size, shot.rgb))
                        action, en, ku, box = process_frame(rgb, trackers[i], ocr, translator)
                    except TranslationError as exc:
                        fails[i] += 1
                        pause = min(60, 5 * 2 ** (fails[i] - 1))
                        blocked_until[i] = time.time() + pause
                        self.status.emit(
                            f"وەرگێڕان سەرکەوتوو نەبوو. دوای {pause} چرکە دووبارە هەوڵ دەدەمەوە"
                        )
                        self.detail.emit(f"[{i + 1}] {exc}")
                        continue
                    except Exception as exc:  # noqa: BLE001
                        self.status.emit("هەڵە لە خوێندنەوەی شاشە")
                        self.detail.emit(f"[{i + 1}] {exc}")
                        slow = 2.0
                        continue
                    if action:
                        if action == "show":
                            fails[i] = 0
                        self.result.emit(i, action, en or "", ku or "", translator.last_provider, box)
                        self.status.emit("کاردەکات")
                wait = self.cfg["interval_ms"] / 1000 - (time.time() - started) + slow
                if wait > 0:
                    time.sleep(wait)


# ----------------------------------------------------------------- main window

class ControlWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.worker = None
        self.overlays = {}
        self.picker = RegionPicker()
        self.picker.picked.connect(self.on_picked)
        self.picker.cancelled.connect(self.show)

        self.setWindowTitle("وەرگێڕی کوردی")
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.resize(430, 600)

        help_label = QLabel(
            "١. «زیادکردنی ناوچە» دابگرە و بە ماوس چوارگۆشەیەک بکێشە بە دەوری دەقی یاریەکە.\n"
            "٢. «دەستپێکردن» دابگرە. وەرگێڕانی کوردی لەسەر دەقە ئینگلیزییەکە دەردەکەوێت.\n"
            "دوای دەستپێکردن ئەم پەنجەرەیە خۆی مینیمایز دەبێت. بۆ وەستاندن لە taskbar بیکەرەوە.\n"
            "یاریەکە دەبێت Borderless/Windowed بێت، نەک Fullscreen."
        )
        help_label.setWordWrap(True)

        self.list = QListWidget()
        self.list.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.add_btn = QPushButton("＋ زیادکردنی ناوچە")
        self.del_btn = QPushButton("سڕینەوەی ناوچەی دیاریکراو")
        self.cover_box = QCheckBox("لەسەر دەقە ئینگلیزییەکە دابنێ (ئەگەر لەرزی کرد، لای ببە)")
        self.cover_box.setChecked(bool(self.cfg.get("cover", True)))
        self.sub_box = QCheckBox("تەنها دەقی ژێرنووس بخوێنەوە (بۆ ناوچەی دوگمە و مینیو لای ببە)")
        self.sub_box.setChecked(bool(self.cfg.get("subtitle_only", True)))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.size_slider.setRange(12, 72)
        self.size_slider.setValue(int(self.cfg.get("font_px", 30)))
        self.size_label = QLabel(f"قەبارەی دەق: {self.size_slider.value()}")
        self.dark_slider = QSlider(Qt.Orientation.Horizontal)
        self.dark_slider.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.dark_slider.setRange(10, 100)
        self.dark_slider.setValue(int(round(float(self.cfg.get("overlay_opacity", 0.85)) * 100)))
        self.dark_label = QLabel(f"تاریکی پشتەوە: {self.dark_slider.value()}%")
        self.start_btn = QPushButton("▶ دەستپێکردن")
        self.status = QLabel("ئامادەیە")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

        row = QHBoxLayout()
        row.addWidget(self.add_btn)
        row.addWidget(self.del_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(help_label)
        lay.addWidget(self.list)
        lay.addLayout(row)
        lay.addWidget(self.cover_box)
        lay.addWidget(self.sub_box)
        lay.addWidget(self.size_label)
        lay.addWidget(self.size_slider)
        lay.addWidget(self.dark_label)
        lay.addWidget(self.dark_slider)
        lay.addWidget(self.start_btn)
        lay.addWidget(self.status)
        lay.addWidget(self.log)

        self.add_btn.clicked.connect(self.add_region)
        self.del_btn.clicked.connect(self.remove_region)
        self.start_btn.clicked.connect(self.toggle)
        self.cover_box.toggled.connect(self.on_cover_toggled)
        self.sub_box.toggled.connect(self.on_subtitle_toggled)
        self.size_slider.valueChanged.connect(self.on_size_changed)
        self.dark_slider.valueChanged.connect(self.on_dark_changed)
        self.refresh_list()
        # Keep this window out of the screen capture, so the OCR never reads our own text.
        self.excluded = exclude_from_capture(self.winId())

    # -- regions
    def refresh_list(self):
        self.list.clear()
        for i, r in enumerate(self.cfg["regions"], 1):
            self.list.addItem(f"{i}:  x={r['x']}  y={r['y']}  {r['w']}×{r['h']}")

    def add_region(self):
        if self.worker:
            self.toggle()
        self.hide()
        self.picker.start()

    def on_picked(self, rect: QRect):
        self.cfg["regions"].append({"x": rect.x(), "y": rect.y(), "w": rect.width(), "h": rect.height()})
        save_config(self.cfg)
        self.refresh_list()
        self.show()

    def remove_region(self):
        row = self.list.currentRow()
        if row < 0:
            return
        if self.worker:
            self.toggle()
        del self.cfg["regions"][row]
        save_config(self.cfg)
        self.refresh_list()

    def on_cover_toggled(self, checked: bool):
        self.cfg["cover"] = checked
        save_config(self.cfg)

    def on_subtitle_toggled(self, checked: bool):
        self.cfg["subtitle_only"] = checked
        save_config(self.cfg)

    def on_size_changed(self, value: int):
        self.cfg["font_px"] = value
        self.size_label.setText(f"قەبارەی دەق: {value}")
        save_config(self.cfg)
        for ov in self.overlays.values():  # applies live, even while running
            ov.font_px = value
            ov.relayout()
            ov.update()

    def on_dark_changed(self, value: int):
        self.cfg["overlay_opacity"] = value / 100
        self.dark_label.setText(f"تاریکی پشتەوە: {value}%")
        save_config(self.cfg)
        for ov in self.overlays.values():
            ov.opacity = value / 100
            ov.update()

    # -- start / stop
    def toggle(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(5000)
            self.worker = None
            self.clear_overlays()
            self.start_btn.setText("▶ دەستپێکردن")
            self.status.setText("وەستا")
            return
        if not self.cfg["regions"]:
            self.status.setText("سەرەتا ناوچەیەک زیاد بکە")
            return
        self.worker = Worker(list(self.cfg["regions"]), self.cfg)
        self.worker.result.connect(self.on_result)
        self.worker.status.connect(self.status.setText)
        self.worker.detail.connect(lambda t: self.log.appendPlainText("! " + t + "\n"))
        self.worker.start()
        self.showMinimized()
        self.start_btn.setText("■ وەستاندن")

    def clear_overlays(self):
        for ov in self.overlays.values():
            ov.hide()
            ov.deleteLater()
        self.overlays.clear()

    def overlay_rect(self, region: dict, overlay: SubtitleOverlay) -> QRect:
        rect = QRect(region["x"], region["y"], region["w"], region["h"])
        if self.cfg.get("cover", True) and overlay.excluded:
            return rect.adjusted(-4, -4, 4, 4)
        # Fallback: put the overlay next to the box (above it, else below it),
        # so the OCR does not read our own overlay.
        above = rect.translated(0, -rect.height() - 8)
        screen = QGuiApplication.primaryScreen().virtualGeometry()
        return above if above.top() >= screen.top() else rect.translated(0, rect.height() + 8)

    def on_result(self, idx: int, action: str, english: str, kurdish: str, provider: str = "", box=None):
        if idx >= len(self.cfg["regions"]):
            return
        if action == "hide":
            if idx in self.overlays:
                self.overlays[idx].hide()
            return
        ov = self.overlays.get(idx)
        if ov is None:
            ov = self.overlays[idx] = SubtitleOverlay(
                self.cfg["overlay_opacity"], int(self.cfg.get("font_px", 30))
            )
        region = self.cfg["regions"][idx]
        cover = None
        if box and self.cfg.get("cover", True) and ov.excluded:
            bx, by, bw, bh = box
            cover = QRect(region["x"] + bx, region["y"] + by, bw, bh)
        ov.show_text(kurdish, self.overlay_rect(region, ov), cover)
        self.log.appendPlainText(f"[{idx + 1}] {english}\n     → {kurdish}   ({provider})\n")

    def closeEvent(self, e):
        if self.worker:
            self.worker.stop()
            self.worker.wait(5000)
        self.clear_overlays()
        super().closeEvent(e)


def lower_priority() -> None:
    """Run below the game's priority, so the game always gets the CPU first."""
    try:
        if sys.platform == "win32":
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass


def main():
    lower_priority()
    app = QApplication(sys.argv)
    win = ControlWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
