"""GUI integration test: drives the real PRISM window (offscreen) and checks that EVERY
operation of EVERY category is wired to a working algorithm.

Run:  python -m pytest tests/test_gui.py -v          (screenshots go to tests/screenshots)
"""
import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen" if os.environ.get("PRISM_VISIBLE") != "1" else os.environ.get("QT_QPA_PLATFORM", "")
os.environ["QT_API"] = "pyside6"
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox  # noqa: E402

from gui import theme  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.operations import CATEGORIES  # noqa: E402
from algorithms import image_basics as B  # noqa: E402

SAMPLES = os.path.join(ROOT, "samples")
SHOTS = os.path.join(os.path.dirname(__file__), "screenshots")
os.makedirs(SHOTS, exist_ok=True)


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(theme.QSS)
    return a


@pytest.fixture()
def win(app):
    w = MainWindow()
    w.resize(1440, 860)
    w.show()
    yield w
    w.wait_idle()
    w.close()


def run(w):
    w.run_current(manual=True)
    w.wait_idle()


def pick_op(w, cat_index, op_index):
    w.select_category(cat_index)
    w.wait_idle()
    w.panel.set_op(w.panel.category.ops[op_index])
    w.wait_idle()


def test_error_when_no_image(win):
    run(win)
    assert "Open an image first" in win.panel.notice.text()
    win.save_image  # exists
    assert win.processed is None


@pytest.mark.parametrize("sample", ["camera_gray.png", "astronaut_rgb.png", "horse_binary.png"])
def test_every_operation_runs(win, sample):
    """All 8 categories x all their operations produce an image, with a gray, RGB and binary input."""
    assert win.load_path(os.path.join(SAMPLES, sample))
    win.wait_idle()
    second = os.path.join(SAMPLES, "coins_gray.png")
    win.panel.load_second(second)
    count = 0
    for ci, cat in enumerate(CATEGORIES):
        for oi, op in enumerate(cat.ops):
            pick_op(win, ci, oi)
            run(win)
            err = win.panel.notice.text() if win.panel.notice.objectName() == "error" else ""
            if op.key == "channel" and win.source.ndim == 2:
                assert "RGB" in err, "gray image must give a clear channel error"
                continue
            assert not err, f"{cat.title}/{op.title} on {sample}: {err}"
            assert win.processed is not None and win.processed.dtype == np.uint8
            assert win.processed.ndim in (2, 3)
            count += 1
    total = sum(len(c.ops) for c in CATEGORIES)          # 27 operations
    assert count == total - (1 if win.source.ndim == 2 else 0)   # only 'RGB channel' is rejected on gray


def test_chain_noise_then_denoise_improves_snr(win):
    from algorithms import restoration as R
    win.load_path(os.path.join(SAMPLES, "camera_gray.png"))
    ci = [c.key for c in CATEGORIES].index("restore")
    pick_op(win, ci, 0)
    run(win)
    noisy = win.processed.copy()
    assert (noisy == 255).mean() > 0.1
    pick_op(win, ci, 1)
    run(win)
    assert "SNR before" in win.panel.notice.text()
    assert R.snr(win.source, win.processed) > R.snr(win.source, noisy)


def test_validation_messages(win):
    win.load_path(os.path.join(SAMPLES, "camera_gray.png"))
    pick_op(win, 1, 3)                                  # point / division
    spin = win.panel._widgets["c"].spin
    spin.setValue(0)
    win._gen += 0
    run(win)
    assert win.panel.notice.objectName() == "error" and "Division by zero" in win.panel.notice.text()
    pick_op(win, 2, 1)                                  # blending w/o second image
    run(win)
    assert "second image" in win.panel.notice.text()
    pick_op(win, 4, 0)                                  # convolution with bad kernel text
    win.panel._widgets["kernel"].table.item(0, 0).setText("abc")
    run(win)
    assert "not a valid number" in win.panel.notice.text()


def test_save_and_reload(win, tmp_path):
    assert win.processed is None
    win.load_path(os.path.join(SAMPLES, "astronaut_rgb.png"))
    pick_op(win, 1, 4)                                  # complement
    run(win)
    out = tmp_path / "result.png"
    assert win.save_to(str(out))
    back = B.load_image(str(out))
    assert np.array_equal(back, 255 - win.source)
    out2 = tmp_path / "noext"
    assert win.save_to(str(out2)) and os.path.exists(str(out2) + ".png")


def test_use_as_input_and_reset(win):
    win.load_path(os.path.join(SAMPLES, "camera_gray.png"))
    pick_op(win, 1, 4)
    run(win)
    first = win.processed.copy()
    win.use_result_as_input()
    win.wait_idle()
    assert np.array_equal(win.source, first)
    assert win.card_orig.btn.isVisibleTo(win)
    win.reset_to_original()
    win.wait_idle()
    assert np.array_equal(win.source, win.original)


def test_bad_file_does_not_crash(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    bad = tmp_path / "x.png"
    bad.write_bytes(b"garbage")
    assert win.load_path(str(bad)) is False


@pytest.mark.skipif(os.environ.get("PRISM_VISIBLE") != "1",
                    reason="screenshots need the real renderer (offscreen has no fonts): set PRISM_VISIBLE=1")
def test_screenshots(win):
    """Capture one screenshot per category for visual inspection."""
    win.load_path(os.path.join(SAMPLES, "astronaut_rgb.png"))
    win.panel.load_second(os.path.join(SAMPLES, "chelsea_rgb.png"))
    shots = [(0, 1, "01_basics"), (1, 5, "02_point"), (2, 0, "03_histogram"), (2, 2, "03c_weighted_blend"),
             (3, 1, "04_neighbourhood"), (4, 2, "05_spatial"), (5, 0, "06_restoration"),
             (6, 2, "07_morphology"), (7, 0, "08_otsu"), (7, 1, "08b_floyd")]
    for ci, oi, name in shots:
        pick_op(win, ci, oi)
        run(win)
        win.grab().save(os.path.join(SHOTS, name + ".png"))
    win.load_path(os.path.join(SAMPLES, "camera_lowcontrast.png"))
    pick_op(win, 2, 3)
    run(win)
    win.grab().save(os.path.join(SHOTS, "03b_stretch.png"))
