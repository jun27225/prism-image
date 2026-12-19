"""Reusable custom widgets: image card, number field, kernel editor, histogram canvas."""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QSizePolicy, QSlider, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from algorithms import histogram as H  # noqa: E402
from algorithms import image_basics as B  # noqa: E402
from algorithms import spatial_filtering as F  # noqa: E402
from . import theme  # noqa: E402


def numpy_to_pixmap(arr: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        img = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(img.copy())            # copy: the numpy buffer may be freed


# ------------------------------------------------------------------ image card
class ImageCard(QFrame):
    """Titled card showing one image, scaled to fit while keeping the aspect ratio."""
    action_clicked = Signal()

    def __init__(self, title: str, action_text: str = ""):
        super().__init__()
        self.setObjectName("card")
        self._arr = None
        self._pix = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        self.meta = QLabel("")
        self.meta.setObjectName("cardMeta")
        self.btn = QPushButton(action_text)
        self.btn.setObjectName("ghost")
        self.btn.setVisible(bool(action_text))
        self.btn.clicked.connect(self.action_clicked)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.meta)
        head.addWidget(self.btn)
        head_w = QWidget()
        head_w.setFixedHeight(32)
        head.setContentsMargins(0, 0, 0, 0)
        head_w.setLayout(head)
        lay.addWidget(head_w)
        self.area = QLabel("")
        self.area.setObjectName("imageArea")
        self.area.setAlignment(Qt.AlignCenter)
        self.area.setMinimumSize(200, 160)
        self.area.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        lay.addWidget(self.area, 1)

    def set_title(self, text):
        self.title.setText(text)

    def set_image(self, arr, placeholder="No image"):
        self._arr = arr
        if arr is None:
            self._pix = None
            self.area.clear()
            self.area.setText(placeholder)
            self.meta.setText("")
            return
        self._pix = numpy_to_pixmap(arr)
        self.meta.setText(f"{arr.shape[1]} x {arr.shape[0]}  ·  {B.image_kind(arr)}")
        self._rescale()

    def _rescale(self):
        if self._pix is None:
            return
        size = self.area.size() - QSize(6, 6)
        mode = Qt.FastTransformation if self._pix.width() * 2 < size.width() else Qt.SmoothTransformation
        self.area.setPixmap(self._pix.scaled(size, Qt.KeepAspectRatio, mode))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()


# ------------------------------------------------------------------ number field
class NumberField(QWidget):
    """Slider + spin box that stay in sync.  `kind` is 'int' or 'float'."""
    valueChanged = Signal()

    def __init__(self, kind, value, lo, hi, step):
        super().__init__()
        self.kind = kind
        self.step = 1 if kind == "int" else step
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(round(lo / self.step), round(hi / self.step))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(self.step)
        self.spin.setDecimals(0 if kind == "int" else (2 if self.step < 0.1 else 1))
        self.spin.setFixedWidth(64)
        self.spin.setAlignment(Qt.AlignRight)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.set_value(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _from_slider(self, v):
        self.spin.blockSignals(True)
        self.spin.setValue(v * self.step)
        self.spin.blockSignals(False)
        self.valueChanged.emit()

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(round(v / self.step))
        self.slider.blockSignals(False)
        self.valueChanged.emit()

    def set_value(self, v):
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(round(v / self.step))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)

    def value(self):
        v = self.spin.value()
        return int(round(v)) if self.kind == "int" else round(float(v), 4)


# ------------------------------------------------------------------ kernel editor
class KernelEditor(QWidget):
    """Preset selector + editable 3x3 table for the convolution tool."""
    valueChanged = Signal()

    def __init__(self, preset="Gaussian 3x3"):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.combo = QComboBox()
        self.combo.addItems(list(F.PRESET_KERNELS) + ["Custom"])
        lay.addWidget(self.combo)
        self.table = QTableWidget(3, 3)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFixedHeight(104)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        lay.addWidget(self.table)
        self.sum_label = QLabel("")
        self.sum_label.setObjectName("cardMeta")
        lay.addWidget(self.sum_label)
        self._filling = False
        self.combo.setCurrentText(preset)
        self._fill(preset)
        self.combo.currentTextChanged.connect(self._preset_changed)
        self.table.itemChanged.connect(self._edited)

    def _fill(self, name):
        if name not in F.PRESET_KERNELS:
            return
        self._filling = True
        for i, row in enumerate(F.PRESET_KERNELS[name]):
            for j, val in enumerate(row):
                it = QTableWidgetItem(f"{val:.4g}")
                it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, it)
        self._filling = False
        self._update_sum()

    def _preset_changed(self, name):
        self._fill(name)
        self.valueChanged.emit()

    def _edited(self, _):
        if self._filling:
            return
        self.combo.blockSignals(True)
        self.combo.setCurrentText("Custom")
        self.combo.blockSignals(False)
        self._update_sum()
        self.valueChanged.emit()

    def _update_sum(self):
        try:
            self.sum_label.setText(f"Sum of weights = {np.array(self.value()).sum():.4g}")
        except ValueError:
            self.sum_label.setText("Enter numbers only")

    def value(self):
        rows = []
        for i in range(3):
            row = []
            for j in range(3):
                it = self.table.item(i, j)
                try:
                    row.append(float(it.text().replace(",", ".")))
                except (ValueError, AttributeError):
                    raise ValueError(f"Kernel cell ({i + 1}, {j + 1}) is not a valid number.")
            rows.append(row)
        return rows


# ------------------------------------------------------------------ histogram
class HistogramCanvas(FigureCanvasQTAgg):
    """Original vs processed histogram, drawn with matplotlib in the PRISM palette."""

    def __init__(self):
        self.fig = Figure(figsize=(6, 2.2), facecolor=theme.SURFACE)
        super().__init__(self.fig)
        self.setMinimumHeight(150)
        self.setStyleSheet(f"background: {theme.SURFACE};")
        self.axes = self.fig.subplots(1, 2)
        self.fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.2, wspace=0.14)
        self.update_plot(None, None)

    def _draw_one(self, ax, img, title, threshold=None):
        ax.clear()
        ax.set_facecolor("#0a0d14")
        for s in ax.spines.values():
            s.set_color(theme.BORDER)
        ax.tick_params(colors=theme.MUTED, labelsize=8, length=2)
        ax.set_title(title, color=theme.MUTED, fontsize=9, loc="left", pad=4)
        ax.set_xlim(0, 255)
        if img is None:
            ax.set_xticks([])
            ax.set_yticks([])
            return
        palette = {"Gray": theme.VIOLET_LIGHT, "R": "#ff6b6b", "G": "#4ade80", "B": "#60a5fa"}
        for name, hist in H.channel_histograms(img).items():
            ax.bar(np.arange(256), hist, width=1.0, color=palette[name],
                   alpha=0.9 if name == "Gray" else 0.55, linewidth=0)
        if threshold is not None:
            ax.axvline(threshold, color=theme.ERROR, linewidth=1.6)
            ax.text(min(threshold + 4, 215), ax.get_ylim()[1] * 0.88, f"T = {threshold}",
                    color=theme.ERROR, fontsize=9)
        ax.set_xlabel("Pixel intensity", color=theme.MUTED, fontsize=8, labelpad=1)

    def update_plot(self, original, processed, threshold=None):
        self._draw_one(self.axes[0], original, "ORIGINAL / INPUT" if original is not None else "", threshold)
        self._draw_one(self.axes[1], processed, "PROCESSED" if processed is not None else "")
        self.draw_idle()
