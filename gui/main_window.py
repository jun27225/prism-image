"""PRISM main window: sidebar + toolbar + control panel + original/processed previews."""
from __future__ import annotations

import os
import traceback

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QStatusBar, QVBoxLayout, QWidget)

from algorithms import image_basics as B
from . import theme
from .control_panel import ControlPanel
from .operations import CATEGORIES, Context
from .widgets import HistogramCanvas, ImageCard

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.webp);;All files (*)"


class _Signals(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)


class _Job(QRunnable):
    """Runs one operation off the GUI thread so big images never freeze the window."""

    def __init__(self, gen, fn, signals):
        super().__init__()
        self.gen, self.fn, self.signals = gen, fn, signals

    def run(self):
        try:
            res = self.fn()
        except ValueError as exc:                       # validation problems: show as-is
            self.signals.failed.emit(self.gen, str(exc))
        except Exception as exc:                        # genuine bug: show type + keep trace in console
            traceback.print_exc()
            self.signals.failed.emit(self.gen, f"Unexpected error ({type(exc).__name__}): {exc}")
        else:
            self.signals.done.emit(self.gen, res)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PRISM – Image Processing Lab")
        self.setWindowIcon(theme.app_icon())
        self.resize(1440, 860)
        self.setMinimumSize(1120, 700)

        self.original = None         # image loaded from disk
        self.source = None           # input of the operations (= original unless chained)
        self.processed = None
        self.noisy = None
        self.file_name = ""
        self._gen = 0
        self._threshold = None
        self.pool = QThreadPool.globalInstance()
        self.signals = _Signals()
        self.signals.done.connect(self._on_done)
        self.signals.failed.connect(self._on_failed)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_sidebar())
        outer.addWidget(self._build_main(), 1)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Open an image to begin  (Ctrl+O)")

        QShortcut(QKeySequence.Open, self, activated=self.open_image)
        QShortcut(QKeySequence.Save, self, activated=self.save_image)
        self.nav_buttons[0].setChecked(True)
        self.select_category(0)

    # ------------------------------------------------------------------ building
    def _build_sidebar(self):
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(258)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(4)
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(theme.logo_pixmap(42))
        titles = QVBoxLayout()
        titles.setSpacing(0)
        b = QLabel("PRISM")
        b.setObjectName("brand")
        s = QLabel("IMAGE PROCESSING LAB")
        s.setObjectName("brandSub")
        titles.addWidget(b)
        titles.addWidget(s)
        head.addWidget(logo)
        head.addSpacing(6)
        head.addLayout(titles)
        head.addStretch(1)
        lay.addLayout(head)
        lay.addSpacing(22)
        h = QLabel("OPERATIONS")
        h.setObjectName("sideHeading")
        lay.addWidget(h)
        lay.addSpacing(4)
        group = QButtonGroup(self)
        group.setExclusive(True)
        self.nav_buttons = []
        for i, cat in enumerate(CATEGORIES):
            btn = QPushButton(f"{i + 1:02d}   {cat.title}")
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=i: self.select_category(k))
            group.addButton(btn)
            lay.addWidget(btn)
            self.nav_buttons.append(btn)
        lay.addStretch(1)
        foot = QLabel("CS303 · Image Processing\nUniversity project")
        foot.setObjectName("sideFoot")
        lay.addWidget(foot)
        return side

    def _build_main(self):
        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("toolbar")
        bar.setFixedHeight(68)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(22, 0, 22, 0)
        bl.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addStretch(1)
        self.page_title = QLabel("")
        self.page_title.setObjectName("pageTitle")
        self.page_sub = QLabel("")
        self.page_sub.setObjectName("pageSub")
        titles.addWidget(self.page_title)
        titles.addWidget(self.page_sub)
        titles.addStretch(1)
        bl.addLayout(titles)
        bl.addStretch(1)
        self.file_chip = QLabel("No image loaded")
        self.file_chip.setObjectName("chip")
        self.file_chip.setFixedHeight(30)
        bl.addWidget(self.file_chip, 0, Qt.AlignVCenter)
        self.open_btn = QPushButton("Open Image")
        self.open_btn.setObjectName("toolPrimary")
        self.open_btn.clicked.connect(self.open_image)
        self.save_btn = QPushButton("Save Image")
        self.save_btn.setObjectName("tool")
        self.save_btn.clicked.connect(self.save_image)
        bl.addWidget(self.open_btn, 0, Qt.AlignVCenter)
        bl.addWidget(self.save_btn, 0, Qt.AlignVCenter)
        col.addWidget(bar)

        body = QHBoxLayout()
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(16)
        self.panel = ControlPanel()
        self.panel.changed.connect(lambda: self.run_current())
        self.panel.apply_clicked.connect(lambda: self.run_current(manual=True))
        self.panel.op_changed.connect(self._op_changed)
        body.addWidget(self.panel)

        right = QVBoxLayout()
        right.setSpacing(14)
        pair = QHBoxLayout()
        pair.setSpacing(14)
        self.card_orig = ImageCard("ORIGINAL", "Reset to original")
        self.card_orig.btn.hide()
        self.card_orig.action_clicked.connect(self.reset_to_original)
        self.card_proc = ImageCard("PROCESSED", "Use as input")
        self.card_proc.action_clicked.connect(self.use_result_as_input)
        pair.addWidget(self.card_orig, 1)
        pair.addWidget(self.card_proc, 1)
        right.addLayout(pair, 1)
        self.hist_card = QFrame()
        self.hist_card.setObjectName("card")
        hl = QVBoxLayout(self.hist_card)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(4)
        t = QLabel("HISTOGRAM")
        t.setObjectName("cardTitle")
        hl.addWidget(t)
        self.hist = HistogramCanvas()
        hl.addWidget(self.hist)
        self.hist_card.setFixedHeight(232)
        right.addWidget(self.hist_card)
        body.addLayout(right, 1)
        col.addLayout(body, 1)
        self.card_orig.set_image(None, "Open an image to begin\n(Ctrl+O)")
        self.card_proc.set_image(None, "The result appears here")
        self.card_proc.btn.setEnabled(False)
        return wrap

    # ------------------------------------------------------------------ navigation
    def select_category(self, index: int):
        cat = CATEGORIES[index]
        self.nav_buttons[index].setChecked(True)
        self.page_title.setText(cat.title)
        self.page_sub.setText(cat.blurb)
        self.hist_card.setVisible(cat.show_hist)
        self._clear_processed()
        self.panel.set_category(cat)          # emits op_changed -> auto run for live ops

    def _op_changed(self):
        self._clear_processed()
        self.panel.clear_notice()
        self.hist.update_plot(self.source, None)
        if self.source is not None and self.panel.op.live:
            self.run_current()

    def _clear_processed(self):
        self._gen += 1                         # drop results of jobs still running
        self.processed = None
        self._threshold = None
        self.card_proc.set_image(None, "The result appears here")
        self.card_proc.btn.setEnabled(False)

    # ------------------------------------------------------------------ files
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", IMAGE_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path: str) -> bool:
        try:
            img = B.load_image(path)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot open image", str(exc))
            return False
        self.original = self.source = img
        self.noisy = None
        self.file_name = os.path.basename(path)
        self.file_chip.setText(f"{self.file_name}  ·  {img.shape[1]}x{img.shape[0]}  ·  {B.image_kind(img)}")
        self.card_orig.set_title("ORIGINAL")
        self.card_orig.btn.hide()
        self.card_orig.set_image(img)
        self._clear_processed()
        self.hist.update_plot(img, None)
        self.statusBar().showMessage(f"Loaded {self.file_name}")
        if self.panel.op.live:
            self.run_current()
        else:
            self.panel.show_info("Image loaded. Press the Apply button to run the operation.")
        return True

    def save_image(self):
        if self.processed is None:
            QMessageBox.information(self, "Nothing to save",
                                    "There is no processed image yet.\nOpen an image and apply an operation first.")
            return
        base = os.path.splitext(self.file_name or "image")[0] + "_prism.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save processed image", base,
                                              "PNG (*.png);;JPEG (*.jpg *.jpeg);;Bitmap (*.bmp);;TIFF (*.tif)")
        if path:
            self.save_to(path)

    def save_to(self, path: str) -> bool:
        if not os.path.splitext(path)[1]:
            path += ".png"
        try:
            B.save_image(path, self.processed)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save image", str(exc))
            return False
        self.statusBar().showMessage(f"Saved {path}")
        return True

    # ------------------------------------------------------------------ chaining
    def use_result_as_input(self):
        if self.processed is None:
            return
        self.source = self.processed
        self.noisy = None
        self.card_orig.set_title("INPUT  (previous result)")
        self.card_orig.btn.show()
        self.card_orig.set_image(self.source)
        self._clear_processed()
        self.hist.update_plot(self.source, None)
        self.panel.show_info("The previous result is now the input image.")
        if self.panel.op.live:
            self.run_current()

    def reset_to_original(self):
        if self.original is None:
            return
        self.source = self.original
        self.noisy = None
        self.card_orig.set_title("ORIGINAL")
        self.card_orig.btn.hide()
        self.card_orig.set_image(self.source)
        self._clear_processed()
        self.hist.update_plot(self.source, None)
        if self.panel.op.live:
            self.run_current()

    # ------------------------------------------------------------------ processing
    def run_current(self, manual: bool = False):
        op = self.panel.op
        if self.source is None:
            self.panel.show_error("Open an image first (Open Image button or Ctrl+O).")
            return
        try:
            values = self.panel.values()
        except ValueError as exc:
            self.panel.show_error(str(exc))
            return
        ctx = Context(self.source, self.processed, self.panel.second, self.noisy)
        self._gen += 1
        gen = self._gen
        self.statusBar().showMessage(f"Running {op.title}...")
        self.pool.start(_Job(gen, lambda: op.run(ctx, values), self.signals))

    def _on_done(self, gen, result):
        if gen != self._gen:
            return                               # stale result
        self.processed = result.image
        self._threshold = result.threshold
        if result.noisy is not None:
            self.noisy = result.noisy
        self.card_proc.set_image(result.image)
        self.card_proc.btn.setEnabled(True)
        self.panel.show_info(result.info) if result.info else self.panel.clear_notice()
        if self.panel.category.show_hist:
            self.hist.update_plot(self.source, self.processed, self._threshold)
        self.statusBar().showMessage(f"{self.panel.op.title} done")

    def _on_failed(self, gen, message):
        if gen != self._gen:
            return
        self.panel.show_error(message)
        self.statusBar().showMessage("Operation failed")

    def wait_idle(self):
        """Block until background jobs finish (used by the automated GUI tests)."""
        from PySide6.QtWidgets import QApplication
        self.pool.waitForDone()
        QApplication.processEvents()
