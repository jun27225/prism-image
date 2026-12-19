"""Context-sensitive control panel: builds sliders / selectors from the Operation spec."""
from __future__ import annotations

import os

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from algorithms import image_basics as B
from .operations import Category, Operation, default_values
from .widgets import KernelEditor, NumberField


class ControlPanel(QFrame):
    changed = Signal()          # a parameter was edited (window decides whether to auto-run)
    apply_clicked = Signal()
    op_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setFixedWidth(318)
        self.category: Category | None = None
        self.op: Operation | None = None
        self.second = None                  # 2nd image for blending
        self.second_name = ""
        self._memory = {}                   # remembered values: (op.key, param.key) -> value
        self._widgets = {}
        self._rows = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        self.cat_title = QLabel("")
        self.cat_title.setObjectName("cardTitle")
        self.cat_blurb = QLabel("")
        self.cat_blurb.setObjectName("desc")
        self.cat_blurb.setWordWrap(True)
        root.addWidget(self.cat_title)
        root.addWidget(self.cat_blurb)

        self.tabs_box = QGridLayout()
        self.tabs_box.setSpacing(6)
        root.addLayout(self.tabs_box)

        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet("background:#262e45;")
        root.addWidget(line)

        self.op_title = QLabel("")
        self.op_title.setObjectName("h2")
        self.op_desc = QLabel("")
        self.op_desc.setObjectName("desc")
        self.op_desc.setWordWrap(True)
        self.formula = QLabel("")
        self.formula.setObjectName("formula")
        self.formula.setWordWrap(True)
        self.lab_tag = QLabel("")
        self.lab_tag.setObjectName("cardMeta")
        for w in (self.op_title, self.op_desc, self.formula, self.lab_tag):
            root.addWidget(w)

        self.params_holder = QWidget()
        self.params_holder.setObjectName("paramsHolder")
        self.params_lay = QVBoxLayout(self.params_holder)
        self.params_lay.setContentsMargins(0, 4, 0, 0)
        self.params_lay.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.params_holder)
        scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(scroll, 1)

        self.notice = QLabel("")
        self.notice.setWordWrap(True)
        self.notice.setMargin(8)
        self.notice.hide()
        root.addWidget(self.notice)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("action")
        self.apply_btn.clicked.connect(self.apply_clicked)
        root.addWidget(self.apply_btn)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(220)
        self._debounce.timeout.connect(self.changed)
        self._tab_buttons = []

    # ---------------------------------------------------------------- category / op
    def set_category(self, cat: Category):
        self.category = cat
        self.cat_title.setText(cat.title.upper())
        self.cat_blurb.setText(cat.blurb)
        for b in self._tab_buttons:
            b.hide()
            b.setParent(None)
            b.deleteLater()
        self._tab_buttons = []
        cols = 2
        for i, op in enumerate(cat.ops):
            b = QPushButton(op.title)
            b.setObjectName("opTab")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, o=op: self.set_op(o))
            self.tabs_box.addWidget(b, i // cols, i % cols)
            self._tab_buttons.append(b)
        self.set_op(cat.ops[0])

    def set_op(self, op: Operation):
        self.op = op
        for b, o in zip(self._tab_buttons, self.category.ops):
            b.setChecked(o is op)
        self.op_title.setText(op.title)
        self.op_desc.setText(op.desc)
        self.formula.setText(op.formula)
        self.lab_tag.setText(f"Reference: {op.lab}")
        self.clear_notice()
        self._build_params()
        self.apply_btn.setText("Apply" if op.live else f"Apply {op.title.lower()}")
        self.op_changed.emit()

    # ---------------------------------------------------------------- parameters
    def _build_params(self):
        while self.params_lay.count():
            item = self.params_lay.takeAt(0)
            w = item.widget()
            if w:                       # remove immediately (deleteLater alone leaves ghosts on screen)
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._widgets, self._rows = {}, {}
        defaults = default_values(self.op)
        for p in self.op.params:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(4)
            if p.kind != "check":
                lab = QLabel(p.label.upper())
                lab.setObjectName("paramLabel")
                bl.addWidget(lab)
            mem = self._memory.get((self.op.key, p.key))
            val = mem if mem is not None else defaults.get(p.key, p.default)
            if p.kind in ("int", "float"):
                w = NumberField(p.kind, val, p.min, p.max, p.step)
                w.valueChanged.connect(self._edited)
            elif p.kind == "choice":
                w = QComboBox()
                for label, data in p.choices:
                    w.addItem(label, data)
                w.setCurrentIndex(max(0, w.findData(val)))
                w.currentIndexChanged.connect(self._edited)
            elif p.kind == "check":
                w = QCheckBox(p.label)
                w.setChecked(bool(val))
                w.toggled.connect(self._edited)
            elif p.kind == "kernel":
                w = KernelEditor(p.default)
                w.valueChanged.connect(self._edited)
            elif p.kind == "image":
                w = self._make_picker()
            else:
                raise ValueError(f"Unknown parameter kind {p.kind}")
            bl.addWidget(w)
            self.params_lay.addWidget(box)
            self._widgets[p.key] = w
            self._rows[p.key] = box
        self.params_lay.addStretch(1)
        self._update_visibility()

    def _make_picker(self):
        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        btn = QPushButton("Load second image...")
        btn.setObjectName("ghost")
        btn.clicked.connect(self.pick_second)
        self.second_label = QLabel(self.second_name or "No second image loaded")
        self.second_label.setObjectName("cardMeta")
        lay.addWidget(btn)
        lay.addWidget(self.second_label)
        return holder

    def pick_second(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose the second image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.webp)")
        if path:
            self.load_second(path)

    def load_second(self, path):
        try:
            self.second = B.load_image(path)
            self.second_name = os.path.basename(path)
        except ValueError as exc:
            self.show_error(str(exc))
            return
        if hasattr(self, "second_label"):
            try:
                self.second_label.setText(f"{self.second_name}  ({self.second.shape[1]}x{self.second.shape[0]})")
            except RuntimeError:
                pass
        self.clear_notice()
        self._edited()

    def _update_visibility(self):
        vals = self._raw_values()
        for p in self.op.params:
            self._rows[p.key].setVisible(p.visible_if(vals) if p.visible_if else True)

    def _raw_values(self):
        out = {}
        for p in self.op.params:
            w = self._widgets[p.key]
            if p.kind in ("int", "float", "kernel"):
                try:
                    out[p.key] = w.value()
                except ValueError:
                    out[p.key] = None
            elif p.kind == "choice":
                out[p.key] = w.currentData()
            elif p.kind == "check":
                out[p.key] = w.isChecked()
            elif p.kind == "image":
                out[p.key] = self.second
        return out

    def values(self) -> dict:
        """Current parameter values (raises ValueError for an invalid kernel)."""
        vals = {}
        for p in self.op.params:
            w = self._widgets[p.key]
            vals[p.key] = w.value() if p.kind == "kernel" else self._raw_values()[p.key]
        return vals

    def _edited(self, *_):
        for p in self.op.params:       # remember choices when switching operations
            if p.kind != "image":
                v = self._raw_values().get(p.key)
                if v is not None:
                    self._memory[(self.op.key, p.key)] = v
        self._update_visibility()
        if self.op.live:
            self._debounce.start()

    # ---------------------------------------------------------------- notices
    def show_error(self, text):
        self.notice.setObjectName("error")
        self.notice.setText("⚠  " + text)
        self.notice.setStyleSheet("")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice.show()

    def show_info(self, text):
        self.notice.setObjectName("info")
        self.notice.setText(text)
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice.show()

    def clear_notice(self):
        self.notice.hide()
        self.notice.setText("")
