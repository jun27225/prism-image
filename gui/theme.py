"""PRISM visual identity: charcoal / navy surfaces with violet accents."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF

BG = "#0d1018"          # window background (charcoal-navy)
SIDEBAR = "#10141f"
SURFACE = "#151a28"     # cards
SURFACE2 = "#1b2133"    # inputs / raised
BORDER = "#262e45"
TEXT = "#e8eaf4"
MUTED = "#8b93ad"
VIOLET = "#8b5cf6"
VIOLET_LIGHT = "#b79cff"
VIOLET_DARK = "#5b3fc4"
ERROR = "#f87171"
OK = "#4ade80"

FONT = '"Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif'

QSS = f"""
* {{ font-family: {FONT}; font-size: 13px; color: {TEXT}; outline: 0; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QToolTip {{ background: {SURFACE2}; color: {TEXT}; border: 1px solid {VIOLET_DARK}; padding: 4px 6px; }}

/* ---------- sidebar ---------- */
QFrame#sidebar {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; }}
QLabel#brand {{ font-size: 21px; font-weight: 700; letter-spacing: 5px; color: {TEXT}; }}
QLabel#brandSub {{ font-size: 10px; letter-spacing: 2px; color: {MUTED}; }}
QLabel#sideHeading {{ font-size: 10px; font-weight: 600; letter-spacing: 2px; color: {MUTED}; padding-left: 6px; }}
QPushButton#nav {{
    text-align: left; padding: 10px 12px; border: 1px solid transparent; border-radius: 10px;
    background: transparent; color: {MUTED}; font-weight: 500;
}}
QPushButton#nav:hover {{ background: {SURFACE}; color: {TEXT}; }}
QPushButton#nav:checked {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(139,92,246,70), stop:1 rgba(139,92,246,12));
    border: 1px solid rgba(139,92,246,110); color: {TEXT}; font-weight: 600;
}}
QLabel#sideFoot {{ color: {MUTED}; font-size: 10px; padding-left: 6px; }}

/* ---------- toolbar ---------- */
QFrame#toolbar {{ background: {BG}; border-bottom: 1px solid {BORDER}; }}
QLabel#pageTitle {{ font-size: 17px; font-weight: 650; }}
QLabel#pageSub {{ color: {MUTED}; font-size: 12px; }}
QLabel#chip {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 4px 12px; color: {MUTED}; }}
QPushButton#tool {{
    background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 9px; padding: 8px 16px; font-weight: 600;
}}
QPushButton#tool:hover {{ border-color: {VIOLET}; background: #20283f; }}
QPushButton#toolPrimary {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {VIOLET}, stop:1 {VIOLET_DARK});
    border: 1px solid {VIOLET}; border-radius: 9px; padding: 8px 18px; font-weight: 650; color: white;
}}
QPushButton#toolPrimary:hover {{ background: {VIOLET}; }}

/* ---------- cards ---------- */
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QLabel#cardTitle {{ font-size: 12px; font-weight: 700; letter-spacing: 2px; color: {VIOLET_LIGHT}; }}
QLabel#cardMeta {{ color: {MUTED}; font-size: 11px; }}
QLabel#imageArea {{ background: #0a0d14; border: 1px solid {BORDER}; border-radius: 10px; color: {MUTED}; }}
QLabel#h2 {{ font-size: 15px; font-weight: 650; }}
QLabel#desc {{ color: {MUTED}; font-size: 12px; }}
QLabel#paramLabel {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QLabel#info {{ background: rgba(139,92,246,22); border: 1px solid rgba(139,92,246,70); border-radius: 9px; color: {TEXT}; }}
QLabel#error {{ background: rgba(248,113,113,22); border: 1px solid rgba(248,113,113,110); border-radius: 9px; color: #ffb4b4; }}
QLabel#formula {{ font-family: "Cascadia Mono", Consolas, monospace; color: {VIOLET_LIGHT}; background: {SURFACE2};
    border-radius: 8px; padding: 6px 10px; font-size: 12px; }}

/* ---------- operation tabs ---------- */
QPushButton#opTab {{
    background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px; color: {MUTED}; font-weight: 600;
}}
QPushButton#opTab:hover {{ color: {TEXT}; border-color: {VIOLET_DARK}; }}
QPushButton#opTab:checked {{ background: {VIOLET}; border-color: {VIOLET}; color: white; }}

/* ---------- inputs ---------- */
QPushButton#action {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {VIOLET}, stop:1 {VIOLET_DARK});
    border: none; border-radius: 9px; padding: 9px 14px; font-weight: 650; color: white;
}}
QPushButton#action:hover {{ background: {VIOLET}; }}
QPushButton#action:disabled {{ background: {SURFACE2}; color: {MUTED}; }}
QPushButton#ghost {{ background: transparent; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px; color: {TEXT}; }}
QPushButton#ghost:hover {{ border-color: {VIOLET}; color: {VIOLET_LIGHT}; }}
QPushButton#ghost:disabled {{ color: {MUTED}; border-color: {SURFACE2}; }}
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px 8px; selection-background-color: {VIOLET};
}}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {{ border-color: {VIOLET_DARK}; }}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {VIOLET}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {SURFACE2}; border: 1px solid {VIOLET_DARK}; selection-background-color: {VIOLET}; padding: 3px; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 17px; height: 17px; border-radius: 5px; border: 1px solid {BORDER}; background: {SURFACE2}; }}
QCheckBox::indicator:checked {{ background: {VIOLET}; border-color: {VIOLET}; }}
QSlider::groove:horizontal {{ height: 5px; background: {SURFACE2}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {VIOLET}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {VIOLET_LIGHT}; width: 15px; height: 15px; margin: -6px 0; border-radius: 8px; border: 2px solid {BG}; }}
QSlider::handle:horizontal:hover {{ background: white; }}
QTableWidget {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 8px; gridline-color: {BORDER}; }}
QTableWidget::item:selected {{ background: {VIOLET_DARK}; }}
QScrollArea, QScrollArea > QWidget > QWidget#paramsHolder {{ border: none; background: transparent; }}
QScrollArea > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QStatusBar {{ background: {SIDEBAR}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}
QSplitter::handle {{ background: transparent; }}
"""


def logo_pixmap(size: int = 64) -> QPixmap:
    """A glass prism splitting white light into a spectrum (drawn in code, no asset files)."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 64.0
    # incoming white ray
    p.setPen(QPen(QColor("#ffffff"), 2.2 * s, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(2 * s, 40 * s), QPointF(24 * s, 33 * s))
    # spectrum rays
    colors = ["#ff5f6d", "#ffb347", "#f6e65b", "#5be37d", "#4cc9f0", "#8b5cf6"]
    for i, c in enumerate(colors):
        p.setPen(QPen(QColor(c), 2.0 * s, Qt.SolidLine, Qt.RoundCap))
        y = (14 + i * 7.6) * s
        p.drawLine(QPointF(42 * s, 30 * s), QPointF(62 * s, y))
    # prism body
    tri = QPolygonF([QPointF(32 * s, 8 * s), QPointF(10 * s, 54 * s), QPointF(54 * s, 54 * s)])
    g = QLinearGradient(QPointF(10 * s, 8 * s), QPointF(54 * s, 54 * s))
    g.setColorAt(0, QColor(183, 156, 255, 235))
    g.setColorAt(1, QColor(91, 63, 196, 235))
    p.setBrush(QBrush(g))
    p.setPen(QPen(QColor("#d9ccff"), 1.6 * s))
    p.drawPolygon(tri)
    p.end()
    return pm


def app_icon() -> QIcon:
    return QIcon(logo_pixmap(128))
