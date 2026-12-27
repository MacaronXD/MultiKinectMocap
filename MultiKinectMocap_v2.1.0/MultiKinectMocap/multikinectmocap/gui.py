"""Main window: connect -> calibrate -> record -> solve -> export."""
import json
import os
import socket
import uuid
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLocale, QObject, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QMenu, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from . import __version__
from .camera import decode
from .export import find_blender, write_bvh, write_fbx, write_vmd
from .frames import MAX_CAMS, Recorder, Take
from .geometry import CalibError
from .i18n import FONTS, LANGS, T, language, now, set_language
from .live import Live
from .process import Calib, calibrate_take, detect_take, solve_motion
from .skeleton import B, I, LEG_POSES, Motion, fk, full_rotations
from .viewport import CamView, Stage, Timeline, figure
from .vmc import VMCSender

DATA = Path(os.environ.get("MULTIKINECTMOCAP_DATA", Path(__file__).parent.parent / "data"))

CSS = """
* { font-family: @FONT@; font-size: 13px; color: #ECE9E2; }
QMainWindow, QDialog, QMessageBox, QWidget#root { background: #24272B; }
QMessageBox QLabel { font-size: 14px; }
QMessageBox QLabel#qt_msgbox_label { min-width: 320px; }
QDialog QPushButton { min-width: 84px; }
QMenu { background: #1D1F22; } QMenu::item:selected { background: #4A4131; }
QWidget#rail { background: #1D1F22; }
QPushButton.step { text-align: left; padding: 13px 18px; border: 0; background: transparent; font-size: 14px; color: #A9AFB6;
                   border-left: 3px solid transparent; }
QPushButton.step:hover { color: #ECE9E2; }
QPushButton.step:disabled { color: #50565D; background: transparent; }
QPushButton.step:checked { color: #FFFFFF; background: #2B2F34; border-left: 3px solid #F0A23B; font-weight: 600; }
QLabel.h { font-size: 19px; font-weight: 600; }
QLabel.p { color: #B4B9BF; }
QLabel.k { color: #9BA1A8; }
QLabel.ok { color: #9CCB86; }  QLabel.warn { color: #F2B45C; }  QLabel.bad { color: #F08A78; }
QPushButton { background: #3A3F46; border: 1px solid #4A5058; border-radius: 5px; padding: 8px 14px; }
QPushButton:hover { background: #454B53; }  QPushButton:disabled { color: #767C83; background: #2E3237; border-color: #383D43; }
QPushButton.main { background: #F0A23B; color: #221A0C; border: 0; font-weight: 700; padding: 11px 14px; font-size: 14px; }
QPushButton.main:hover { background: #F7B255; }  QPushButton.main:disabled { background: #57493233; color: #8B8374; }
QPushButton.rec { background: #D9503F; color: #FFFFFF; border: 0; font-weight: 700; padding: 11px 14px; font-size: 14px; }
QPushButton.rec:hover { background: #E56454; }
QPushButton.upd { background: #3A3323; color: #F7C77A; border: 1px solid #6B5A33; padding: 6px 8px; font-size: 12px; }
QPushButton.upd:hover { background: #4A4131; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QListWidget:focus { border: 1px solid #F0A23B; }
QLineEdit, QSpinBox, QComboBox, QListWidget { background: #1D1F22; border: 1px solid #434950; border-radius: 4px; padding: 5px 7px; }
QComboBox QAbstractItemView { background: #1D1F22; selection-background-color: #4A4131; }
QListWidget::item { padding: 7px 5px; }  QListWidget::item:selected { background: #4A4131; color: #FFFFFF; }
QProgressBar { background: #1D1F22; border: 0; border-radius: 3px; height: 6px; }  QProgressBar::chunk { background: #F0A23B; border-radius: 3px; }
QSlider::groove:horizontal { height: 4px; background: #4A5058; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #ECE9E2; }
QFrame.line { background: #363B41; max-height: 1px; }
QScrollArea { border: 0; background: transparent; }  QScrollArea > QWidget > QWidget { background: #24272B; }
QScrollBar:vertical { width: 8px; background: transparent; }  QScrollBar::handle:vertical { background: #4A5058; border-radius: 4px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #5B626A; border-radius: 3px; background: #1D1F22; }
QCheckBox::indicator:checked { background: #F0A23B; border-color: #F0A23B; image: url("@RES@/check.png"); }
QCheckBox:focus { color: #FFFFFF; }
QSpinBox::up-button, QSpinBox::down-button { width: 20px; border: 0; background: transparent; }
QSpinBox::up-arrow { image: url("@RES@/up.png"); width: 9px; height: 6px; }
QSpinBox::down-arrow, QComboBox::down-arrow { image: url("@RES@/down.png"); width: 9px; height: 6px; }
QComboBox::drop-down { border: 0; width: 24px; }
QPushButton.step:focus { border: 0; border-left: 3px solid #F0A23B; }
QToolTip { background: #1D1F22; color: #ECE9E2; border: 1px solid #4A5058; }
""".replace("@RES@", (Path(__file__).parent / "res").as_posix())


USB_HELP = (T("Windowsの設定で次の2つを確認してください。\n1. プライバシーとセキュリティ → マイク: 「デスクトップアプリがマイクにアクセスできるようにする」をオン\n2. システム → サウンド → Kinectのマイク(Xbox NUI Sensor)→ オーディオ強化をオフ"))


def _help():
    return T("\n\n確認してください:\n・電源アダプターとUSBケーブルの接続\n・UsbDkがインストール済みか(setup.batで案内)\n・Kinectごとに別のUSB 3.0コントローラーへ接続しているか(「USB接続をチェック」で確認できます)")


def _framing(s, upper=False):
    """Hint next to the frame rate when the performer's feet or head are cut off."""
    if np.sum(s > .5) < 6:
        return T("   人が写っていません") if not np.any(s > .5) else ""
    if not upper and max(s[15], s[16], s[24], s[25]) < .4:
        return T("   足先が写っていません")
    return T("   頭が写っていません") if s[17] < .3 else ""


class Job(QThread):
    """Runs fn(progress, cancelled) off the UI thread."""
    prog = Signal(object, float)                           # object: keeps a message translatable
    ok = Signal(object)
    fail = Signal(str, str)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.cancelled = fn, False

    def run(self):
        last = [0.]

        def say(s, f=0.):
            if time.time() - last[0] > .06 or f >= 1:
                last[0] = time.time()
                self.prog.emit(s, float(f))
        try:
            self.ok.emit(self.fn(say, lambda: self.cancelled))
        except Exception as e:
            self.fail.emit(str(e) or type(e).__name__, traceback.format_exc())


class _Tr:
    """Remembers its text as a message, so that it can be shown again in another language."""

    def __init__(self, t=""):
        super().__init__()
        self.setText(t)

    def setText(self, t):
        self.msg = t
        super().setText(t)

    def retranslate(self):
        self.setText(now(self.msg))


class Lab(_Tr, QLabel):
    pass


class Btn(_Tr, QPushButton):
    pass


class Chk(_Tr, QCheckBox):
    pass


def css():
    return CSS.replace("@FONT@", FONTS[language()])


def ask(parent, title, text):
    """Yes/No question with translated buttons; No is the default."""
    b = QMessageBox(QMessageBox.Question, title, text, QMessageBox.NoButton, parent)
    y, n = b.addButton(T("はい"), QMessageBox.YesRole), b.addButton(T("いいえ"), QMessageBox.NoRole)
    b.setDefaultButton(n)
    b.setEscapeButton(n)
    b.exec()
    return b.clickedButton() is y


def cls(w, c):
    w.setProperty("class", c)
    w.style().unpolish(w)
    w.style().polish(w)
    return w


def label(t="", c="p"):
    w = Lab(t)
    w.setWordWrap(True)
    return cls(w, c)


def button(t, fn, c=None):
    w = Btn(t)
    w.clicked.connect(lambda: fn())
    return cls(w, c) if c else w


def row(*ws):
    h = QHBoxLayout()
    h.setSpacing(8)
    for w in ws:
        h.addWidget(w) if isinstance(w, QWidget) else h.addStretch(w) if isinstance(w, int) else h.addLayout(w)
    return h


def slider(lo, hi, v):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(v)
    return s


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"MultiKinectMocap {__version__}")
        self.resize(1440, 880)
        self.set = QSettings("MultiKinectMocap", "app")
        if not self.set.allKeys():                         # take over the settings saved under the former name
            old = QSettings("TriKinectMocap", "app")
            for k in old.allKeys():
                self.set.setValue(k, old.value(k))
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "takes").mkdir(exist_ok=True)
        self.live, self.job, self.demo, self.net = None, None, False, None
        self.calib, self.take, self.motion, self.P = None, None, None, None
        self.motions, self.Ps = [], []                    # everyone in the take (motions[0] is self.motion)
        self.frame, self.playing, self.t_play = 0, False, 0.
        self.count, self.after_count, self.rec_mode, self.rec_t0, self.rec_len = 0, None, None, 0., 0.
        self.tick_n = 0
        self.rec_remote, self.pending, self.found_none, self.local_note = [], [], False, None
        self.hooks, self.take_info = [], ""
        lang = self.set.value("lang")
        if not lang:                                       # first start: follow Windows; earlier versions were Japanese
            lang = "ja" if self.set.allKeys() else QLocale.system().name()[:2]
        set_language(str(lang))
        self.set.setValue("lang", language())
        QApplication.instance().setStyleSheet(css())
        self._build()
        self._role()
        up = str(self.set.value("upper", "false")) == "true"
        lp = str(self.set.value("legs", "straight" if str(self.set.value("straight", "false")) == "true" else "stand"))
        for c in (self.c_upper, self.c_upper2):
            c.setChecked(up)
            c.toggled.connect(self._upper)
        for q in (self.q_pose, self.q_pose2):
            q.setCurrentIndex(max(0, q.findData(lp)))
            q.currentIndexChanged.connect(lambda i, q=q: self._legs(q.itemData(i)))
        self._upper(up)
        self.n_people2.setValue(self.n_people.value())
        for sp in (self.n_people, self.n_people2):
            sp.valueChanged.connect(self._people)
        self._people(self.n_people.value())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.stage.setFocus()
        self.go(0)
        QShortcut(QKeySequence(Qt.Key_Space), self, self.toggle_play)
        QShortcut(QKeySequence("Ctrl+R"), self, self.toggle_record)
        QShortcut(QKeySequence("Ctrl+B"), self, self.b_bones.toggle)
        for k in "0123456789":                            # expressions (digits typed into a text box stay there)
            QShortcut(QKeySequence(k), self, lambda k=k: self._expr_key(k))
            QShortcut(QKeySequence(Qt.KeypadModifier | Qt.Key(Qt.Key_0.value + int(k))), self, lambda k=k: self._expr_key(k))
        self.b_bones.setChecked(str(self.set.value("bones_only", "false")) == "true")
        mp = str(self.set.value("model", ""))
        if mp and Path(mp).exists():
            self.load_model(mp, quiet=True)               # the model used last time
        self.upd_result = None
        if self.c_upd.isChecked() and time.time() - float(self.set.value("upd_last", 0) or 0) > 20 * 3600:
            QTimer.singleShot(4000, lambda: self.check_updates(False))

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        rail = QWidget(objectName="rail")
        rail.setFixedWidth(184)
        v = QVBoxLayout(rail)
        v.setContentsMargins(0, 18, 0, 14)
        v.setSpacing(0)
        self.steps = QButtonGroup(self)
        for i, t in enumerate((T("1  接続"), T("2  キャリブレーション"), T("3  撮影"), T("4  解析"), T("5  書き出し"))):
            b = cls(Btn(t), "step")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.TabFocus)
            b.clicked.connect(lambda _, i=i: self.go(i))
            self.steps.addButton(b, i)
            v.addWidget(b)
        v.addStretch(1)
        self.b_upd = cls(QPushButton(""), "upd")
        self.b_upd.setCursor(Qt.PointingHandCursor)
        self.b_upd.clicked.connect(self._update_clicked)
        self.b_upd.hide()
        ub = QHBoxLayout()
        ub.setContentsMargins(14, 0, 14, 8)
        ub.addWidget(self.b_upd)
        v.addLayout(ub)
        self.q_lang = QComboBox()
        for c, n in LANGS:
            self.q_lang.addItem(n, c)
        self.q_lang.setCurrentIndex([c for c, _ in LANGS].index(language()))
        self.q_lang.currentIndexChanged.connect(lambda _: self.change_language(self.q_lang.currentData()))
        self.hook(lambda: self.q_lang.setToolTip(T("表示言語")))
        lb = QHBoxLayout()
        lb.setContentsMargins(14, 0, 14, 12)
        lb.addWidget(self.q_lang)
        v.addLayout(lb)
        self.stat = label("", "k")
        self.stat.setContentsMargins(18, 0, 8, 0)
        v.addWidget(self.stat)
        h.addWidget(rail)
        self.pages = QStackedWidget()
        self.pages.setFixedWidth(336)
        for f in (self._p_connect, self._p_calib, self._p_record, self._p_solve, self._p_export):
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.setContentsMargins(22, 20, 18, 18)
            lay.setSpacing(10)
            f(lay)
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            sc.setWidget(w)
            self.pages.addWidget(sc)
        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self.pages, 1)
        self.busy = QWidget()
        self.busy.setFixedWidth(336)
        b = QVBoxLayout(self.busy)
        b.setContentsMargins(22, 8, 18, 18)
        self.busy_t, self.bar = label("", "p"), QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.busy_c = button(T("中止"), self.cancel_job)
        b.addWidget(self.busy_t)
        b.addWidget(self.bar)
        b.addLayout(row(1, self.busy_c))
        self.busy.hide()
        side.addWidget(self.busy)
        h.addLayout(side)
        m = QVBoxLayout()
        m.setContentsMargins(0, 0, 0, 0)
        m.setSpacing(2)
        self.stage = Stage()
        self.stage.setFocusPolicy(Qt.ClickFocus)
        m.addWidget(self.stage, 5)
        over = QHBoxLayout(self.stage)
        over.setContentsMargins(12, 12, 12, 12)
        self.b_bones = Btn(T("ボーンのみ表示"))
        self.b_bones.setCheckable(True)
        self.hook(lambda: self.b_bones.setToolTip(T("カメラ映像を隠し、ボーンだけを表示します (Ctrl+B)")))
        self.b_bones.setFocusPolicy(Qt.TabFocus)
        self.b_bones.toggled.connect(self._bones)
        self.b_model = Btn(T("モデルを表示"))
        self.b_model.setFocusPolicy(Qt.TabFocus)
        self.hook(lambda: self.b_model.setToolTip(T("棒人間の代わりにMMD・VRMなどのモデルを表示します")))
        self.b_model.clicked.connect(self._model_menu)
        self.model_job = None
        self.hook(self._model_text)
        over.addStretch(1)
        over.addWidget(self.b_model, 0, Qt.AlignTop)
        over.addWidget(self.b_bones, 0, Qt.AlignTop)
        self.tl_box = QWidget()
        t = QHBoxLayout(self.tl_box)
        t.setContentsMargins(10, 4, 14, 4)
        self.play_b = button(T("再生"), self.toggle_play)
        self.play_b.setFixedWidth(74)
        self.tl = Timeline()
        self.tl.moved.connect(self.seek)
        self.tl.range_changed.connect(lambda a, b: self._range_text())
        self.time_l = label("", "k")
        self.time_l.setFixedWidth(104)
        for w in (self.play_b, self.tl, self.time_l):
            t.addWidget(w, 1 if w is self.tl else 0)
        self.tl_box.hide()
        m.addWidget(self.tl_box)
        self.strip = QGridLayout()
        self.strip.setSpacing(2)
        self.cv = [CamView("") for i in range(MAX_CAMS)]
        self.hook(lambda: [setattr(c, "title", T("カメラ{v0}", v0=i + 1)) for i, c in enumerate(self.cv)])
        self.views_n = 0
        m.addLayout(self.strip, 2)
        self.main_col = m
        self.set_views(3)
        h.addLayout(m, 1)

    def hook(self, fn):
        """Run fn now and after every language change."""
        self.hooks.append(fn)
        fn()

    def change_language(self, code):
        if code == language():
            return
        set_language(code)
        self.set.setValue("lang", code)
        QApplication.instance().setStyleSheet(css())
        for w in self.findChildren(QWidget):
            if isinstance(w, _Tr):
                w.retranslate()
        for fn in self.hooks:
            fn()
        self.take_info = now(self.take_info)
        self.list_takes(select=False)
        self._range_text()
        if self.motion is not None:
            self.time_l.setText(self._time_text())
        self._stat()
        self.refresh()
        for c in self.cv:
            c.update()
        self.stage.update()

    # ------------------------------------------------------------------ character model in the 3D view
    def _model_menu(self):
        if self.model_job:
            return
        if self.stage.model is None:
            self.pick_model()
            return
        mn = QMenu(self)
        mv = self.stage.model
        if mv.phys is not None:
            a = mn.addAction(T("髪・スカートなどを揺らす(物理演算)"))
            a.setCheckable(True)
            a.setChecked(mv.physics)
            a.toggled.connect(self._physics)
        else:
            a = mn.addAction(T("このモデルには揺れものの設定がありません"))
            a.setEnabled(False)
        mn.addSeparator()
        mn.addAction(T("別のモデルを読み込む…"), self.pick_model)
        if self.n_people.value() > 1:
            for pid in range(1, self.n_people.value()):
                mn.addAction(T("{v0}人目のモデルを選ぶ…", v0=pid + 1), lambda pid=pid: self.pick_model(pid))
        mn.addAction(T("棒人間の表示に戻す"), self.clear_model)
        mn.exec(self.b_model.mapToGlobal(self.b_model.rect().bottomLeft()))

    def _people(self, n):
        """How many performers to follow (live and analysis)."""
        for sp in (self.n_people, self.n_people2):
            if sp.value() != n:
                sp.blockSignals(True)
                sp.setValue(n)
                sp.blockSignals(False)
        self.set.setValue("people", n)
        self.l_one.setVisible(n > 1)
        if self.live:
            self.live.set_people(n)
        self.stage.poses, self.stage.labels = [], []

    def _person_view(self, pid):
        """Model view of one person: their own model if one was chosen, otherwise a copy of the first one."""
        mv = self.stage.models.get(pid)
        if mv is None and self.stage.model is not None:
            if pid == 0:
                return self.stage.model
            path = str(self.set.value(f"model_{pid + 1}", ""))
            if path and Path(path).exists() and not self.model_job and pid not in getattr(self, "model_tried", set()):
                self.model_tried = getattr(self, "model_tried", set()) | {pid}
                self.load_model(path, quiet=True, pid=pid)
            mv = self.stage.models[pid] = self.stage.model.copy()
            mv.physics, mv.is_copy = self.stage.model.physics, True
        return mv

    def _physics(self, on):
        self.set.setValue("physics", "true" if on else "false")
        for mv in [self.stage.model] + list(self.stage.models.values()):
            if mv is not None:
                mv.physics = on
                mv.reset_physics()
        self.stage.update()

    def _model_text(self):
        if self.model_job:
            self.b_model.setText(T("モデルを読み込み中…"))
        elif self.stage.model is not None:
            n = self.stage.model.m.name
            self.b_model.setText(T("モデル: {v0}", v0=n if len(n) <= 18 else n[:17] + "…"))
        else:
            self.b_model.setText(T("モデルを表示"))

    def pick_model(self, pid=0):
        start = str(self.set.value("model", "")) or str(Path.home())
        f, _ = QFileDialog.getOpenFileName(self, T("表示するモデルを選択"), start,
                                           T("モデル (*.pmx *.pmd *.vrm *.glb *.gltf *.fbx);;すべて (*)"))
        if f:
            self.load_model(f, pid=pid)

    def load_model(self, path, quiet=False, pid=0):
        """Reads the model in the background; the clay figure stays until it is ready."""
        from .models import load_model
        from .render import ModelView, tpose
        box = {}

        def work():
            try:
                v = ModelView(load_model(path, DATA / "model_cache"))
                r, R, b = tpose()
                v.render(r, R, b, np.eye(3), np.array([0, 1., -3]), 80., 64, 64)    # compiles the drawing code once
                if v.phys is not None:
                    v.render(r + [0, 0, .01], R, b, np.eye(3), np.array([0, 1., -3]), 80., 64, 64)   # and the physics
                v.reset_physics()
                box["view"] = v
            except Exception as e:
                box["error"] = e
        th = threading.Thread(target=work, daemon=True)
        self.model_job = (th, box, path, quiet, pid)
        th.start()
        self._model_text()

    def _model_done(self):
        th, box, path, quiet, pid = self.model_job
        if th.is_alive():
            return
        self.model_job = None
        if "view" in box and pid > 0:                     # someone else's own model
            box["view"].physics = str(self.set.value("physics", "true")) == "true"
            self.stage.models[pid] = box["view"]
            self.set.setValue(f"model_{pid + 1}", path)
        elif "view" in box:
            self.stage.model = box["view"]
            self.stage.model.physics = str(self.set.value("physics", "true")) == "true"
            self.stage.models = {k: v for k, v in self.stage.models.items() if not getattr(v, "is_copy", False)}
            self.set.setValue("model", path)
            m = box["view"].m
            if m.kind == "pmx" and not self.e_pmx.text().strip():
                self.e_pmx.setText(path)                  # the VMD export can use its bone names too
        elif not quiet:
            e = box.get("error")
            QMessageBox.warning(self, T("モデルを読み込めませんでした"), f"{Path(path).name}\n\n{e}")
        self._model_text()
        self.stage.update()

    def clear_model(self):
        self.stage.model = None
        self.stage.models = {}
        self.set.setValue("model", "")
        for k in range(2, 5):
            self.set.setValue(f"model_{k}", "")
        self._model_text()
        self.stage.update()

    def _bones(self, on):
        CamView.bones_only = on
        self.set.setValue("bones_only", "true" if on else "false")
        self.b_bones.setText(T("カメラ映像を表示") if on else T("ボーンのみ表示"))
        if on:
            self.stage.cloud = None                        # the point cloud shows the person too
        self.c_cloud.setEnabled(not on)
        for c in self.cv:
            c.update()
        self.stage.update()

    def set_views(self, n):
        """Show n camera pictures: one row up to four, two rows above."""
        n = max(1, min(n, MAX_CAMS))
        if n == self.views_n:
            return
        self.views_n = n
        for c in self.cv:
            self.strip.removeWidget(c)
        cols = n if n <= 4 else (n + 1) // 2
        for k in range(MAX_CAMS):
            self.strip.setColumnStretch(k, 1 if k < cols else 0)
        for i, c in enumerate(self.cv):
            if i < n:
                self.strip.addWidget(c, i // cols, i % cols)
            c.setVisible(i < n)
        self.main_col.setStretchFactor(self.strip, 2 if n <= 4 else 3)

    def _p_connect(self, v):
        v.addWidget(label(T("Kinectを接続"), "h"))
        self.q_role = QComboBox()
        self.q_role.addItem("", "main")
        self.q_role.addItem("", "sub")
        self.hook(lambda: (self.q_role.setItemText(0, T("メインPC(録画・解析)")), self.q_role.setItemText(1, T("サブPC(映像を送る)"))))
        self.q_role.setCurrentIndex(1 if self.set.value("role") == "sub" else 0)
        v.addLayout(row(label(T("このPCの役割"), "k"), self.q_role))
        self.l_intro = label("")
        v.addWidget(self.l_intro)
        self.w_main = QWidget()
        mv = QVBoxLayout(self.w_main)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(8)
        self.q_n = QComboBox()
        for k in range(MAX_CAMS + 1):
            self.q_n.addItem("", k)
        self.hook(lambda: [self.q_n.setItemText(k, T("{k}台", k=k) if k else T("つながっている全部")) for k in range(MAX_CAMS + 1)])
        self.q_n.setCurrentIndex(int(self.set.value("cams", 0)))
        self.q_n.currentIndexChanged.connect(lambda i: self.set.setValue("cams", i))
        mv.addLayout(row(label(T("使う台数"), "k"), self.q_n))
        self.c_subs = Chk(T("サブPCのKinectも使う"))
        self.c_subs.setChecked(str(self.set.value("use_subs", "false")) == "true")
        self.c_subs.toggled.connect(lambda on: (self.set.setValue("use_subs", "true" if on else "false"), self._role()))
        mv.addWidget(self.c_subs)
        self.e_subip = QLineEdit(str(self.set.value("sub_ip", "")))
        self.hook(lambda: self.e_subip.setPlaceholderText(T("見つからないとき: サブPCのIPアドレス")))
        self.e_subip.editingFinished.connect(lambda: self.set.setValue("sub_ip", self.e_subip.text().strip()))
        mv.addWidget(self.e_subip)
        v.addWidget(self.w_main)
        self.b_conn = button(T("Kinectに接続"), lambda: self.connect_rig(False), "main")
        self.b_demo = button(T("デモで試す(Kinect不要)"), lambda: self.connect_rig(True))
        self.b_disc = button(T("切断"), self.disconnect_rig)
        v.addWidget(self.b_conn)
        v.addWidget(self.b_demo)
        v.addWidget(self.b_disc)
        self.l_conn = label("", "p")
        v.addWidget(self.l_conn)
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("カラー画像の明るさ(露光)"), "k"))
        self.s_exp = slider(4, 33, int(self.set.value("exposure", 16)))
        self.l_exp = label("", "k")
        self.s_exp.valueChanged.connect(self._exposure)
        v.addLayout(row(self.s_exp, self.l_exp))
        self._exposure()
        v.addWidget(label(T("明るくすると動きがぶれやすくなります。できるだけ部屋の照明を明るくして、値は16ms前後にしてください。")))
        self.c_cloud = Chk(T("3D画面に点群を表示"))
        v.addWidget(self.c_cloud)
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(button(T("USB接続をチェック"), self.check_usb))
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("更新のお知らせ"), "k"))
        self.c_upd = Chk(T("起動時に新しいバージョンを確認する"))
        self.c_upd.setChecked(str(self.set.value("upd_on", "true")) == "true")
        self.c_upd.toggled.connect(lambda on: self.set.setValue("upd_on", "true" if on else "false"))
        v.addWidget(self.c_upd)
        self.e_repo = QLineEdit(str(self.set.value("upd_repo", "")))
        self.hook(lambda: self.e_repo.setPlaceholderText(T("配布元のGitHub(例: ユーザー名/MultiKinectMocap)")))
        self.e_repo.editingFinished.connect(lambda: self.set.setValue("upd_repo", self.e_repo.text().strip()))
        v.addWidget(self.e_repo)
        v.addWidget(button(T("今すぐ確認"), lambda: self.check_updates(True)))
        self.l_upd = label(T("Pythonの新しいバージョンも確認します。アプリの更新は、配布元のGitHubを入れたときだけ確認します。"))
        v.addWidget(self.l_upd)
        v.addStretch(1)
        self.q_role.currentIndexChanged.connect(lambda _: self._role(True))

    def _upper(self, on):
        """Upper-body mode for rooms where the legs are out of view."""
        for c in (self.c_upper, self.c_upper2):
            if c.isChecked() != on:
                c.blockSignals(True)
                c.setChecked(on)
                c.blockSignals(False)
        self.w_upper.setVisible(on)
        self.w_legs2.setVisible(on)
        self.c_foot.setEnabled(not on)
        self.set.setValue("upper", "true" if on else "false")
        self.set.setValue("height", self.n_height.value())
        self.set.setValue("legs", self.leg_pose())
        self._legs_hint()
        if self.live:
            self.live.set_upper(on, self.n_height.value() / 100, self.leg_pose())

    def leg_pose(self):
        return self.q_pose.currentData() or "stand"

    def _legs(self, pose):
        """Upper-body mode: pose of the legs (standing, straight, on a chair, against a wall)."""
        for q in (self.q_pose, self.q_pose2):
            i = q.findData(pose)
            if q.currentIndex() != i:
                q.blockSignals(True)
                q.setCurrentIndex(i)
                q.blockSignals(False)
        self._upper(self.c_upper.isChecked())

    def _legs_hint(self):
        self.l_legs.setText({
            "stand": T("腰の真下に立たせます。しゃがむと膝が曲がります。"),
            "straight": T("膝を曲げず、腰から真下に伸ばします。しゃがむと足が床より下がります。"),
            "sit": T("太ももを前に、すねを床へ下ろします。椅子に座ったまま撮るときに使います。"),
            "lean": T("足を前に出し、脚をほぼまっすぐにします。壁に背中を預けて撮るときに使います。"),
        }[self.leg_pose()])

    def _legs_box(self):
        q = QComboBox()
        for k in LEG_POSES:
            q.addItem("", k)
        names = {"stand": "立つ", "straight": "まっすぐ伸ばす", "sit": "椅子に座る", "lean": "壁に寄りかかる"}
        self.hook(lambda: [q.setItemText(i, T(names[k])) for i, k in enumerate(LEG_POSES)])
        return q

    def _role(self, changed=False):
        sub = self.q_role.currentData() == "sub"
        if changed:
            self.set.setValue("role", "sub" if sub else "main")
        self.l_intro.setText(T("サブPCでは、つないだKinectの映像をメインPCへ送ります。録画はこのPCに高画質で保存され、録画が終わるとメインPCへ送られます。")
                             if sub else T("使うKinect v2(1〜8台)をすべてPCに接続してから押してください。初回はAIモデル(数百MB)をダウンロードします。"))
        self.w_main.setVisible(not sub)
        self.e_subip.setVisible(self.c_subs.isChecked())
        self.b_conn.setText(T("サブPCとして開始") if sub else T("Kinectに接続"))
        for i in range(1, 5):
            self.steps.button(i).setEnabled(not sub)
        if sub and getattr(self, "page", 0):
            self.go(0)

    def _p_calib(self, v):
        v.addWidget(label(T("キャリブレーション"), "h"))
        v.addWidget(label(T("道具は不要です。1人で撮影範囲の中央に立ち、開始後に次の動きをしてください。\n\n・直径1.5mほどの円を、ゆっくり2周歩く\n・途中で両腕を上げ下げし、1回しゃがむ\n・全カメラに頭から足先まで写る範囲で動く")))
        self.l_one = label(T("キャリブレーションは1人で行ってください。ほかの人はKinectに写らない場所で待ってください。"), "warn")
        v.addWidget(self.l_one)
        self.c_upper = Chk(T("足が写らない部屋で使う(上半身モード)"))
        v.addWidget(self.c_upper)
        self.w_upper = QWidget()
        uv_ = QVBoxLayout(self.w_upper)
        uv_.setContentsMargins(0, 0, 0, 0)
        self.n_height = QSpinBox()
        self.n_height.setRange(100, 220)
        self.n_height.setSuffix(" cm")
        self.n_height.setValue(int(self.set.value("height", 165)))
        self.n_height.valueChanged.connect(lambda _: self._upper(self.c_upper.isChecked()))
        uv_.addLayout(row(label(T("身長"), "k"), self.n_height, 1))
        uv_.addWidget(label(T("脚はカメラで測らず、選んだポーズで腰の下に作ります。腰から上が全カメラに写っていれば撮影できます。床が見えないときは、身長から床の高さを推定します。"), "k"))
        self.q_pose = self._legs_box()
        uv_.addLayout(row(label(T("脚のポーズ"), "k"), self.q_pose, 1))
        self.l_legs = label("", "k")
        self.hook(lambda: self._legs_hint() if hasattr(self, "q_pose2") else None)
        uv_.addWidget(self.l_legs)
        v.addWidget(self.w_upper)
        self.n_cd = QSpinBox()
        self.n_cd.setRange(0, 30)
        self.n_cd.setValue(int(self.set.value("countdown", 5)))
        self.hook(lambda: self.n_cd.setSuffix(T(" 秒後に開始")))
        self.n_len = QSpinBox()
        self.n_len.setRange(15, 90)
        self.n_len.setValue(30)
        self.hook(lambda: self.n_len.setSuffix(T(" 秒間")))
        v.addLayout(row(self.n_cd, self.n_len))
        self.b_cal = button(T("キャリブレーション開始"), self.start_calib, "main")
        v.addWidget(self.b_cal)
        self.l_cal = label("", "p")
        v.addWidget(self.l_cal)
        v.addWidget(label(T("Kinectを少しでも動かしたら、もう一度行ってください。")))
        v.addStretch(1)

    def _p_record(self, v):
        v.addWidget(label(T("撮影"), "h"))
        self.e_name = QLineEdit()
        self.hook(lambda: self.e_name.setPlaceholderText(T("テイク名(省略可)")))
        v.addWidget(self.e_name)
        self.n_cd2 = QSpinBox()
        self.n_cd2.setRange(0, 30)
        self.n_cd2.setValue(int(self.set.value("countdown", 5)))
        self.hook(lambda: self.n_cd2.setSuffix(T(" 秒後に開始")))
        v.addWidget(self.n_cd2)
        self.n_people = QSpinBox()
        self.n_people.setRange(1, 4)
        self.n_people.setValue(int(self.set.value("people", 1)))
        self.hook(lambda: (self.n_people.setPrefix(T("撮影する人数: ")), self.n_people.setSuffix(T(" 人"))))
        v.addWidget(self.n_people)
        self.b_rec = button(T("録画開始  (Ctrl+R)"), self.toggle_record, "rec")
        v.addWidget(self.b_rec)
        self.l_rec = label("", "p")
        v.addWidget(self.l_rec)
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("リアルタイムのなめらかさ"), "k"))
        self.s_live = slider(5, 30, int(self.set.value("live_smooth", 10)))
        self.s_live.valueChanged.connect(self._live_smooth)
        v.addWidget(self.s_live)
        v.addWidget(label(T("右にするほど揺れが減り、動きの追従は遅くなります。")))
        v.addWidget(cls(QFrame(), "line"))
        self.c_vmc = Chk(T("Unity / Unreal / Blenderへリアルタイム送信"))
        self.c_vmc.toggled.connect(self._vmc)
        v.addWidget(self.c_vmc)
        self.e_host = QLineEdit(str(self.set.value("vmc_host", "127.0.0.1")))
        self.n_port = QSpinBox()
        self.n_port.setRange(1, 65535)
        self.n_port.setValue(int(self.set.value("vmc_port", 39539)))
        v.addLayout(row(self.e_host, self.n_port))
        v.addWidget(label(T("VMCプロトコルで送信します。受信側でも同じポート番号を設定してください。複数人のときは、2人目以降はポート番号+1、+2、+3に送信します。")))
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("音楽に合わせて撮影"), "k"))
        self.c_music = Chk(T("録画の開始と同時に曲を流す"))
        self.c_music.setChecked(str(self.set.value("music_on", "false")) == "true")
        self.c_music.toggled.connect(lambda on: self.set.setValue("music_on", "true" if on else "false"))
        v.addWidget(self.c_music)
        self.e_music = QLineEdit(str(self.set.value("music", "")))
        self.hook(lambda: self.e_music.setPlaceholderText(T("曲のファイル(WAV・MP3)")))
        self.e_music.editingFinished.connect(lambda: self.set.setValue("music", self.e_music.text().strip()))
        v.addLayout(row(self.e_music, button(T("選択"), self.pick_music)))
        self.c_music_end = Chk(T("曲が終わったら録画を止める"))
        self.c_music_end.setChecked(str(self.set.value("music_end", "true")) == "true")
        self.c_music_end.toggled.connect(lambda on: self.set.setValue("music_end", "true" if on else "false"))
        v.addWidget(self.c_music_end)
        v.addWidget(label(T("カウントダウンのあと、録画と同時に曲が始まります。書き出しで曲の始まりを0フレーム目にそろえられます。MMDで使う曲はWAVにしてください。")))
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("手と指"), "k"))
        self.c_hands = Chk(T("指の動きを読み取る"))
        self.c_hands.setChecked(str(self.set.value("hands_live", "true")) == "true")
        self.c_hands.toggled.connect(self._hands_live)
        v.addWidget(self.c_hands)
        v.addWidget(label(T("手首の向きと指の曲げ伸ばしを、その手がよく見えるカメラで読み取ります。手が小さく写るほど(カメラから遠いほど)精度が下がります。")))
        v.addWidget(cls(QFrame(), "line"))
        self._p_face(v)
        v.addStretch(1)

    # ------------------------------------------------------------------ update notices
    def check_updates(self, manual):
        """Looks for a newer app (GitHub releases of the repo set) and a newer Python, in the background."""
        if getattr(self, "upd_thread", None) and self.upd_thread.is_alive():
            return
        repo = self.e_repo.text().strip()
        self.set.setValue("upd_repo", repo)
        if manual:
            self.l_upd.setText(T("確認中…"))
            cls(self.l_upd, "p")
        box = {}

        def run():
            from .update import check
            box["r"] = check(repo, __version__)
        self.upd_thread = threading.Thread(target=run, daemon=True)
        self.upd_thread.start()

        def poll():
            if self.upd_thread.is_alive():
                QTimer.singleShot(300, poll)
                return
            self._update_result(box.get("r") or {}, manual)
        QTimer.singleShot(300, poll)

    def _update_result(self, r, manual):
        self.set.setValue("upd_last", time.time())
        self.upd_result = r
        lines = []
        if r.get("app"):
            lines.append(T("新しいMultiKinectMocap {v0} があります。", v0=r["app"][0]))
        if r.get("python"):
            lines.append(T("新しいPython {v0} が出ています。setup.bat を実行すると、使うライブラリが対応していれば切り替わります(対応前なら今のままです)。", v0=r["python"]))
        if lines:
            self.b_upd.setText(T("更新があります"))
            self.b_upd.show()
        else:
            self.b_upd.hide()
        if manual:
            if lines:
                self.l_upd.setText("\n".join(lines))
                cls(self.l_upd, "ok")
            elif r.get("error"):
                self.l_upd.setText(T("確認できませんでした(インターネット接続を確認してください)。"))
                cls(self.l_upd, "warn")
            else:
                self.l_upd.setText(T("最新です。") + ("" if self.e_repo.text().strip() else "\n" + T("アプリの更新は、配布元のGitHubを入れると確認できます。")))
                cls(self.l_upd, "ok")

    def _update_clicked(self):
        r = self.upd_result or {}
        if r.get("app") and ask(self, T("新しいバージョン"), T("新しいMultiKinectMocap {v0} があります。\n配布ページを開きますか?", v0=r["app"][0]) +
                                ("\n\n" + T("新しいPython {v0} も出ています。", v0=r["python"]) if r.get("python") else "")):
            QDesktopServices.openUrl(QUrl(r["app"][1]))
        elif r.get("python") and not r.get("app"):
            QMessageBox.information(self, T("新しいPython"), T("新しいPython {v0} が出ています。\nアプリを閉じてから setup.bat を実行すると、使うライブラリが新しいPythonに対応していれば自動で切り替わります。まだ対応していなければ、今の環境のまま使えます。", v0=r["python"]))

    def pick_music(self):
        f, _ = QFileDialog.getOpenFileName(self, T("曲を選択"), self.e_music.text() or str(Path.home()),
                                           T("音声 (*.wav *.mp3 *.m4a *.wma);;すべて (*)"))
        if f:
            self.e_music.setText(f)
            self.set.setValue("music", f)
            self.c_music.setChecked(True)

    def _music_file(self):
        p = Path(self.e_music.text().strip())
        return p if self.c_music.isChecked() and p.is_file() else None

    def _hands_live(self, on):
        self.set.setValue("hands_live", "true" if on else "false")
        if self.live:
            self.live.hands_on = on

    def _p_face(self, v):
        from .face import KeyExpression
        from .audio import devices
        self.kexpr, self.face_events, self.voice_rec, self.mic = KeyExpression(), None, None, None
        self.voice_lock = threading.Lock()
        self.voice_out, self.voice_t, self.voice_lv = {}, -1e9, 0.
        v.addWidget(label(T("表情"), "k"))
        self.c_face = Chk(T("まばたき・口の動きをカメラで読み取る"))
        self.c_face.setChecked(str(self.set.value("face_cam", "true")) == "true")
        self.c_face.toggled.connect(self._face_cam)
        v.addWidget(self.c_face)
        self.c_voice = Chk(T("マイクの声で口を動かす(口パク)"))
        self.q_mic = QComboBox()
        self.q_mic.addItem("", -1)
        for i, n in devices():
            self.q_mic.addItem(n, i)
        self.hook(lambda: self.q_mic.setItemText(0, T("Windowsの既定のマイク")))
        want = int(self.set.value("mic", -1))
        self.q_mic.setCurrentIndex(max(0, self.q_mic.findData(want)))
        self.q_mic.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.q_mic.setMinimumContentsLength(14)
        has_mic = self.q_mic.count() > 1
        self.c_voice.setEnabled(has_mic)
        if not has_mic:
            self.hook(lambda: self.c_voice.setToolTip(T("マイクが見つかりません")))
        self.c_voice.setChecked(has_mic and str(self.set.value("face_voice", "true")) == "true")
        v.addWidget(self.c_voice)
        v.addWidget(self.q_mic)
        self.l_voice = QProgressBar()                      # voice level
        self.l_voice.setRange(0, 100)
        self.l_voice.setTextVisible(False)
        self.l_voice.setFixedHeight(6)
        v.addWidget(self.l_voice)
        self.l_mic = label("", "k")
        v.addWidget(self.l_mic)
        self.c_voice.toggled.connect(lambda on: self._voice(on))
        self.q_mic.currentIndexChanged.connect(lambda _: self._voice(self.c_voice.isChecked()))
        self.hook(lambda: self.l_keys.setText(T("数字キーで表情を切り替え(同じキーでもとに戻る)") + "\n" + self._keys_text())
                  if hasattr(self, "l_keys") else None)
        self.l_keys = label("", "k")
        v.addWidget(self.l_keys)
        self.l_keys.setText(T("数字キーで表情を切り替え(同じキーでもとに戻る)") + "\n" + self._keys_text())
        self.l_expr = label("", "p")
        v.addWidget(self.l_expr)
        self._expr_text()
        QTimer.singleShot(0, lambda: self._voice(self.c_voice.isChecked()))

    def _keys_text(self):
        from .face import KEYS, preset_label
        items = [f"{k} {preset_label(p)}" for k, p in KEYS.items()] + ["0 " + T("普通")]
        return "\n".join("　".join(items[i:i + 3]) for i in range(0, len(items), 3))

    def _expr_text(self):
        from .face import preset_label
        p = self.kexpr.target
        self.l_expr.setText(T("今の表情: {v0}", v0=preset_label(p) if p else T("普通")))

    def _expr_key(self, k):
        if k == "0":
            self.kexpr.set(None)
        else:
            self.kexpr.press(k)
        if self.face_events is not None:
            self.face_events.append((time.perf_counter(), self.kexpr.target))
        self._expr_text()

    def _face_cam(self, on):
        self.set.setValue("face_cam", "true" if on else "false")
        if self.live:
            self.live.face_on = on

    def _voice(self, on):
        """Starts / stops the microphone (only while the voice option is on)."""
        from .audio import Mic
        from .face import VoiceAnalyzer
        self.set.setValue("face_voice", "true" if on else "false")
        self.set.setValue("mic", self.q_mic.currentData())
        if self.mic:
            self.mic.close()
            self.mic = None
        self.l_voice.setValue(0)
        self.l_voice.setVisible(on)
        self.l_mic.setText("")
        if not on or self.q_role.currentData() == "sub":
            return
        va = VoiceAnalyzer(16000)

        def got(x, t):
            res = va.feed(x)
            rec = self.voice_rec
            if rec:
                rec.add(x, t)
            if res:
                with self.voice_lock:
                    self.voice_out, self.voice_lv = res[-1], va.level
                    if va.active:
                        self.voice_t = time.perf_counter()
        try:
            self.mic = Mic(self.q_mic.currentData(), got)
        except Exception as e:
            self.l_mic.setText(T("マイクを開けません"))
            log(f"mic: {e}")

    def _face_now(self):
        """Expression weights of this moment for the live view: camera / voice / keys."""
        from .face import compose
        now = time.perf_counter()
        auto = {}
        if self.live:
            with self.live.lock:
                auto = dict(self.live.face_auto)
        with self.voice_lock:
            if now - self.voice_t < .25:                      # while speaking, the voice shapes the mouth
                for c in ("aa", "ih", "ou", "ee", "oh"):
                    auto[c] = self.voice_out.get(c, 0.)
            lv = self.voice_lv
        if self.mic:
            self.l_voice.setValue(int(lv * 100))
        return compose(auto, self.kexpr.step(now))

    def _p_solve(self, v):
        v.addWidget(label(T("高精度で解析"), "h"))
        self.takes = QListWidget()
        self.takes.setMinimumHeight(190)
        self.takes.currentItemChanged.connect(lambda *_: self.open_take())
        v.addWidget(self.takes)
        self.l_take = label("", "p")
        v.addWidget(self.l_take)
        v.addWidget(label(T("なめらかさ"), "k"))
        self.s_smooth = slider(4, 25, int(self.set.value("smooth", 10)))
        v.addWidget(self.s_smooth)
        self.c_foot = Chk(T("足のすべりを抑える"))
        self.c_foot.setChecked(True)
        v.addWidget(self.c_foot)
        self.c_hands2 = Chk(T("指の動きも解析する"))
        self.c_hands2.setChecked(str(self.set.value("hands_solve", "true")) == "true")
        self.c_hands2.toggled.connect(lambda on: self.set.setValue("hands_solve", "true" if on else "false"))
        v.addWidget(self.c_hands2)
        self.n_people2 = QSpinBox()
        self.n_people2.setRange(1, 4)
        self.hook(lambda: (self.n_people2.setPrefix(T("解析する人数: ")), self.n_people2.setSuffix(T(" 人"))))
        v.addWidget(self.n_people2)
        self.c_upper2 = Chk(T("足が写らない部屋で使う(上半身モード)"))
        v.addWidget(self.c_upper2)
        self.q_pose2 = self._legs_box()
        self.w_legs2 = QWidget()
        self.w_legs2.setLayout(row(label(T("脚のポーズ"), "k"), self.q_pose2, 1))
        self.w_legs2.layout().setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.w_legs2)
        self.b_pull = button(T("サブPCから録画を受け取る"), self.pull_pending)
        v.addWidget(self.b_pull)
        self.b_solve = button(T("解析する"), self.start_solve, "main")
        v.addWidget(self.b_solve)
        v.addWidget(label(T("録画を最初から解析し直すので、リアルタイムより正確です。設定を変えた2回目以降はすぐ終わります。")))
        v.addLayout(row(button(T("フォルダーを開く"), self.open_take_dir), button(T("録画を削除"), self.delete_take)))
        self.c_mplay = Chk(T("再生するとき曲も流す"))
        self.c_mplay.setChecked(str(self.set.value("music_play", "true")) == "true")
        self.c_mplay.toggled.connect(self._music_play_toggled)
        v.addWidget(self.c_mplay)
        v.addWidget(cls(QFrame(), "line"))
        v.addWidget(label(T("編集"), "h"))
        v.addLayout(row(button(T("ここを開始に"), self.mark_in), button(T("ここを終了に"), self.mark_out)))
        self.b_trim = button(T("選んだ範囲だけ残す"), self.edit_trim)
        v.addWidget(self.b_trim)
        self.s_esm = slider(1, 6, int(self.set.value("edit_smooth", 3)))
        self.s_esm.valueChanged.connect(lambda x: self.set.setValue("edit_smooth", x))
        self.b_esm = button(T("選んだ範囲をなめらかに"), self.edit_smooth)
        v.addWidget(self.b_esm)
        v.addLayout(row(label(T("強さ"), "k"), self.s_esm))
        self.b_undo = button(T("元に戻す"), self.edit_undo)
        v.addWidget(self.b_undo)
        self.l_edit = label(T("範囲はタイムライン両端のつまみか、上のボタンで選びます。編集した結果は保存され、書き出しに使われます。「解析する」をやり直すと編集前に戻ります。"))
        v.addWidget(self.l_edit)
        v.addStretch(1)

    # ------------------------------------------------------------------ 4 edit
    def mark_in(self):
        if self.motion is not None:
            self.tl.a = min(self.frame, self.tl.b - 1)
            self.tl.update()
            self._range_text()

    def mark_out(self):
        if self.motion is not None:
            self.tl.b = max(self.frame, self.tl.a + 1)
            self.tl.update()
            self._range_text()

    def _motion_files(self):
        d = self.take.dir
        first = getattr(self, "motion_file", None) or d / "motion.npz"
        return [first] + [d / f"motion_p{k + 2}.npz" for k in range(len(self.motions) - 1)]

    def _apply_edit(self, ms, keep_range=None, note=""):
        for m, f in zip(ms, self._motion_files()):
            m.save(f)
        self.playing = False
        self.set_motion(ms[0], ms[1:])
        if keep_range:
            self.tl.a, self.tl.b = keep_range
            self.tl.update()
            self._range_text()
        self.l_edit.setText(note)
        cls(self.l_edit, "ok")
        self.refresh()

    def _remember(self):
        if not hasattr(self, "undo"):
            self.undo = []
        self.undo.append(([m.copy() for m in (self.motions or [self.motion])], self.tl.a, self.tl.b, self.take.dir))
        del self.undo[:-10]

    def edit_trim(self):
        if self.motion is None or self.job:
            return
        a, b = self.tl.a, self.tl.b
        if a == 0 and b >= len(self.motion) - 1:
            self.l_edit.setText(T("先にタイムラインで残す範囲を選んでください。"))
            cls(self.l_edit, "warn")
            return
        self._remember()
        ms = [m.cut(a, min(b + 1, len(m))) for m in (self.motions or [self.motion])]
        self._apply_edit(ms, None, T("{v0:.2f}〜{v1:.2f}秒を残しました。", v0=a / self.motion.fps, v1=b / self.motion.fps))

    def edit_smooth(self):
        if self.motion is None or self.job:
            return
        from .edit import smooth_range
        a, b = self.tl.a, self.tl.b
        self._remember()
        st = self.s_esm.value()
        ms = [smooth_range(m, a, min(b, len(m) - 1), 1.0 + st * .9) for m in (self.motions or [self.motion])]
        self._apply_edit(ms, (a, b), T("{v0:.2f}〜{v1:.2f}秒をなめらかにしました(強さ {v2})。", v0=a / self.motion.fps, v1=b / self.motion.fps, v2=st))

    def edit_undo(self):
        u = getattr(self, "undo", [])
        while u and (self.take is None or u[-1][3] != self.take.dir):
            u.pop()
        if not u or self.job:
            self.l_edit.setText(T("元に戻せる編集はありません。"))
            cls(self.l_edit, "warn")
            return
        ms, a, b, _ = u.pop()
        self._apply_edit(ms, (a, b), T("ひとつ前の状態に戻しました。"))

    def _p_export(self, v):
        v.addWidget(label(T("書き出し"), "h"))
        self.l_range = label("", "p")
        v.addWidget(self.l_range)
        self.c_vmd = Chk("MMD(.vmd)")
        self.c_bvh = Chk("Blender(.bvh)")
        self.c_fbx = Chk("Unity / Unreal Engine(.fbx)")
        for c, k in ((self.c_vmd, "vmd"), (self.c_bvh, "bvh"), (self.c_fbx, "fbx")):
            c.setChecked(str(self.set.value("ex_" + k, "true")) == "true")
            c.setStyleSheet("font-size:14px")
        v.addWidget(self.c_vmd)
        self.e_pmx = QLineEdit(str(self.set.value("pmx", "")))
        self.hook(lambda: self.e_pmx.setPlaceholderText(T("使用するPMXモデル(推奨)")))
        v.addLayout(row(self.e_pmx, button(T("選択"), self.pick_pmx)))
        self.q_legs = QComboBox()
        self.q_legs.addItem("", "ik")
        self.q_legs.addItem("", "fk")
        self.q_legs.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.q_legs.setMinimumContentsLength(12)
        self.hook(lambda: (self.q_legs.setItemText(0, T("足はIKで動かす(接地が安定)")), self.q_legs.setItemText(1, T("足は回転で動かす(IKオフ)"))))
        v.addWidget(self.q_legs)
        v.addWidget(label(T("モデルを指定すると、腕の初期角度と脚の長さに合わせて調整します。")))
        self.c_vface = Chk(T("表情(まばたき・口パク・キー)も書き出す"))
        self.c_vface.setChecked(str(self.set.value("ex_face", "true")) == "true")
        self.c_vface.toggled.connect(lambda on: self.set.setValue("ex_face", "true" if on else "false"))
        v.addWidget(self.c_vface)
        self.c_xmusic = Chk(T("曲の始まりを0フレーム目にする"))
        self.c_xmusic.setChecked(str(self.set.value("ex_music", "true")) == "true")
        self.c_xmusic.toggled.connect(lambda on: self.set.setValue("ex_music", "true" if on else "false"))
        self.n_moff = QSpinBox()
        self.n_moff.setRange(-2000, 2000)
        self.n_moff.setSingleStep(10)
        self.n_moff.setValue(int(self.set.value("music_offset", 0)))
        self.n_moff.valueChanged.connect(lambda x: self.set.setValue("music_offset", x))
        self.hook(lambda: (self.n_moff.setPrefix(T("ずれの補正 ")), self.n_moff.setSuffix(" ms")))
        self.w_xmusic = QWidget()
        wm = QVBoxLayout(self.w_xmusic)
        wm.setContentsMargins(0, 0, 0, 0)
        wm.addWidget(self.c_xmusic)
        wm.addWidget(self.n_moff)
        wm.addWidget(label(T("曲を流して撮影した録画のときに使えます。曲のファイルも同じフォルダーに書き出します。動きが曲より遅れて見えるときは、補正をマイナスにしてください。")))
        self.c_xfing = Chk(T("指の動きも書き出す"))
        self.c_xfing.setChecked(str(self.set.value("ex_fingers", "true")) == "true")
        self.c_xfing.toggled.connect(lambda on: self.set.setValue("ex_fingers", "true" if on else "false"))
        v.addWidget(self.c_xfing)
        v.addWidget(self.c_bvh)
        v.addWidget(self.c_fbx)
        self.l_bl = label("", "p")
        v.addWidget(self.l_bl)
        self.b_bl = button(T("Blenderの場所を指定"), self.pick_blender)
        v.addWidget(self.b_bl)
        v.addWidget(self.w_xmusic)
        self.b_ex = button(T("書き出す"), self.export, "main")
        v.addWidget(self.b_ex)
        self.l_ex = label("", "p")
        v.addWidget(self.l_ex)
        v.addStretch(1)

    # ------------------------------------------------------------------ navigation
    def go(self, i):
        self.steps.button(i).setChecked(True)
        self.pages.setCurrentIndex(i)
        self.page = i
        if i < 3:
            self.playing = False
            if self.live:
                self.set_views(len(self.live.rig.cams))
        if i == 3:
            self.list_takes()
        if i == 4:
            self.w_xmusic.setVisible(self._take_music() is not None)
            b = self.blender()
            self.l_bl.setText(T("FBXの変換に使用: {v0}", v0=Path(b).parent.name) if b else T("FBXの書き出しにはBlender(無料)が必要です。"))
            cls(self.l_bl, "p" if b else "warn")
            self._range_text()
        self.tl_box.setVisible(i >= 3 and self.motion is not None)
        self.refresh()

    def refresh(self):
        on, busy = self.live is not None, self.job is not None
        cal = bool(on and self.live.calib)
        free = not busy and self.rec_mode is None and not self.count
        self.b_conn.setEnabled(not on and free)
        self.b_demo.setEnabled(not on and free)
        self.q_n.setEnabled(not on and free)
        self.q_role.setEnabled(not on and free)
        self.w_main.setEnabled(not on and free)
        sub = self.q_role.currentData() == "sub"
        live_subs = {x.id for x in getattr(self.live.rig, "subs", []) if x.link is not None} if on else set()
        self.b_pull.setVisible(bool(self.pending))
        self.b_pull.setEnabled(free and any(e["id"] in live_subs for e in self.pending))
        self.b_disc.setVisible(on)
        self.b_disc.setEnabled(free)
        self.b_cal.setEnabled(on and free)
        self.b_rec.setEnabled(on and not busy and self.rec_mode != "calib")
        self.b_rec.setText(T("録画停止  (Ctrl+R)") if self.rec_mode == "take" or (self.count and self.after_count == "take") else T("録画開始  (Ctrl+R)"))
        self.b_solve.setEnabled(self.take is not None and free)
        self.b_ex.setEnabled(self.motion is not None and free)
        for b in (self.b_trim, self.b_esm, self.b_undo):
            b.setEnabled(self.motion is not None and free)
        if self.page < 3:
            s = self.stage
            if on and sub:
                s.text, s.sub = T("サブPCとして動作中です"), T("録画の開始・停止と解析は、メインPCで行います")
            elif not on:
                s.text, s.sub = T("Kinectに接続すると、ここに動きが表示されます"), T("手元にKinectがなくても「デモで試す」で全工程を体験できます")
            elif not cal:
                s.text, s.sub = T("次は「2 キャリブレーション」です"), (T("床の位置を測ると、3Dの動きが表示されます") if len(self.live.rig.cams) == 1
                                                        else T("カメラ同士の位置関係を測ると、3Dの動きが表示されます"))
            else:
                s.text = s.sub = ""
        elif self.motion is None:
            self.stage.text, self.stage.sub = (T("「解析する」を押すと、ここで結果を確認できます"), "") if self.take else (T("録画を選んでください"), "")
        else:
            self.stage.text = self.stage.sub = ""
        self._calib_text()

    # ------------------------------------------------------------------ background work
    def run_job(self, fn, ok, text="", cancel=True):
        self.job = Job(fn)
        self.busy_t.setText(text)
        self.bar.setRange(0, 0)
        self.busy_c.setVisible(cancel)
        self.busy_c.setEnabled(True)
        self.busy.show()

        def prog(s, f):
            self.busy_t.setText(s)
            self.bar.setRange(0, 0 if f <= 0 else 1000)
            self.bar.setValue(int(f * 1000))

        def done(r):
            self.job = None
            self.busy.hide()
            if self.live:
                self.live.paused = False
            if r is not None:
                ok(r)
            self.refresh()

        def fail(m, tb):
            self.job = None
            self.busy.hide()
            if self.live:
                self.live.paused = False
            log(tb)
            self.refresh()
            QMessageBox.warning(self, T("うまくいきませんでした"), m)
        self.job.prog.connect(prog)
        self.job.ok.connect(done)
        self.job.fail.connect(fail)
        if self.live:
            self.live.paused = True                        # leave the GPU to the job
        self._keep = self.job                              # the QThread must outlive its signals
        self.job.start()
        self.refresh()

    def cancel_job(self):
        if self.job:
            self.job.cancelled = True
            self.busy_c.setEnabled(False)

    # ------------------------------------------------------------------ 1 connect
    def calib_path(self):
        return DATA / ("calibration_demo.json" if self.demo else "calibration.json")

    def connect_rig(self, demo):
        self.demo = demo
        self.calib = None
        if self.calib_path().exists():
            try:
                self.calib = Calib.load(self.calib_path())
            except Exception:
                log(traceback.format_exc())
        exp = self.s_exp.value()
        want = self.q_n.currentData()
        sub_role = self.q_role.currentData() == "sub"
        use_subs = self.c_subs.isChecked() and not sub_role
        extra = [x for x in self.e_subip.text().replace("、", ",").split(",") if x.strip()]
        if not self.set.value("sub_id"):
            self.set.setValue("sub_id", uuid.uuid4().hex)
        sid = str(self.set.value("sub_id"))
        self.found_none, self.local_note = False, None

        def work(say, _):
            from .demo import DemoRig
            if sub_role:
                return self._start_sub(demo, sid, exp, say)
            subs = []
            if use_subs:
                from .net import RemoteSub, discover
                say(T("サブPCを探しています"))
                for info in discover(extra).values():
                    say(T("サブPC「{name}」に接続中", name=info["name"]))
                    s = RemoteSub(info, socket.gethostname())
                    if s.connect():
                        subs.append(s)
                self.found_none = not subs

            def make(cb):
                local = None
                try:
                    if demo:
                        local = DemoRig(cb, 2, which=[0, 1], total=3) if subs else \
                            DemoRig(cb, want or 3, people=self.n_people.value())
                    else:
                        from .kinect import KinectRig
                        local = KinectRig(cb, max_cams=want or MAX_CAMS, exposure_ms=exp, status=lambda s: say(s))
                except Exception as e:
                    if not subs or type(e).__name__ != "KinectError":
                        raise
                    self.local_note = e                      # no Kinect on this PC: the sub PCs alone
                if not subs:
                    return local
                from .net import CombinedRig
                return CombinedRig(cb, local, subs)
            try:
                if demo:
                    say(T("デモを準備中"))
                    return Live(make, None, self.calib)
                from .posenet import POSE, PoseNet, fetch
                if self.net is None:
                    say(T("AIモデルを読み込み中"))
                    self.net = PoseNet("fast", say)
                    fetch(POSE["best"][0], say)            # so that calibration and solving also work offline
                return Live(make, self.net, self.calib)
            except Exception as e:
                for s in subs:
                    s.close()
                if type(e).__name__ != "KinectError":
                    raise
                from .kinect import drain_log
                log("\n".join(drain_log()))
                raise type(e)(str(e) + _help())

        def ok(l):
            self.live = l
            self.warned = False
            l.smooth = self.s_live.value() / 10
            l.set_upper(self.c_upper.isChecked(), self.n_height.value() / 100, self.leg_pose())
            l.face_on = self.c_face.isChecked()
            l.hands_on = self.c_hands.isChecked()
            l.set_people(self.n_people.value())
            n = len(l.rig.cams)
            self.set_views(n)
            if getattr(l, "server", None):
                self.l_conn.setText(l.server.status_text())
                cls(self.l_conn, "ok")
                return
            t = T("{n}台を使用中", n=n)
            subs = getattr(l.rig, "subs", [])
            if subs:
                t = T("このPC: {n}台", n=len(l.rig.local.cams) if l.rig.local else 0)
                for s in subs:
                    t += "\n" + T("サブPC「{name}」: {n}台", name=s.name, n=len(s.cams))
            if self.found_none:
                t += "\n" + T("サブPCが見つかりませんでした。サブPCで「サブPCとして開始」を押してあるか、同じネットワークにつながっているかを確認してください。")
            if l.rig.failed:
                t += T("。{v0}台は起動できませんでした(USBの帯域不足の可能性があります)", v0=len(l.rig.failed))
            elif want and n < want:
                t += T("。{want}台を選んでいますが、{n}台しか見つかりません", want=want, n=n)
            if n == 1:
                t += T("\n1台では、体の陰に隠れた腕や脚、後ろ向きの動きは崩れやすくなります。")
            self.l_conn.setText(t)
            cls(self.l_conn, "warn" if l.rig.failed or (want and n < want) or self.found_none else "ok")
            if self.c_vmc.isChecked():
                self._vmc(True)
            if not l.calib:
                self.go(1)
        self.run_job(work, ok, T("接続中"), cancel=False)

    def _start_sub(self, demo, sid, exp, say):
        """This PC becomes a sub PC: its Kinects are previewed here and streamed to the main PC."""
        from .demo import DemoRig
        from .net import SKEW, SubServer
        srv = SubServer(DATA, sid)

        def hook(cb):
            def f(fr):
                fr.t += SKEW
                cb(fr)
                srv.push(fr)
            return f
        try:
            if demo:
                say(T("デモを準備中"))
                live = Live(lambda cb: DemoRig(hook(cb), 1, which=[2], total=3), None, None)
            else:
                from .kinect import KinectError, KinectRig, drain_log
                try:
                    live = Live(lambda cb: KinectRig(hook(cb), exposure_ms=exp, status=lambda s: say(s)), None, None)
                except KinectError as e:
                    log("\n".join(drain_log()))
                    raise KinectError(str(e) + _help())
        except Exception:
            srv.close()
            raise
        srv.attach(live)
        live.server = srv
        return live

    def _drain(self):
        """Keep the sensor log on disk while running, so that a drop-out can be traced afterwards."""
        l = self.live
        if l and not self.job:
            ev, l.rig.events = list(l.rig.events), []
            if l.rig.kind == "kinect":
                from .kinect import drain_log
                ev += drain_log()
            log("\n".join(ev))
            if l.rig.kind == "kinect" and sum(l.rig.breaks) >= 2 and not self.warned:
                self.warned = True
                self.l_conn.setText(T("Kinectの接続が何度も切れています。\n") + USB_HELP)
                cls(self.l_conn, "warn")
                self.go(0) if not self.rec_mode and not self.count else None

    def disconnect_rig(self):
        if self.live:
            if getattr(self.live, "server", None):
                self.live.server.close()
            self.live.close()
            if self.live.rig.kind == "kinect":
                from .kinect import drain_log
                log("\n".join(drain_log()))
            self.live = None
        self.l_conn.setText("")
        self.stage.segs, self.stage.cams, self.stage.cloud, self.stage.pose = None, [], None, None
        for c in self.cv:
            c.show_frame(None)
        self.refresh()

    def _exposure(self):
        v = self.s_exp.value()
        self.l_exp.setText(f"{v} ms")
        self.l_exp.setFixedWidth(44)
        self.set.setValue("exposure", v)
        if self.live:
            self.live.rig.set_exposure(v)

    def check_usb(self):
        from .usbcheck import report
        self.run_job(lambda say, _: report(), lambda t: QMessageBox.information(self, T("USB接続のチェック"), t), T("USB接続を確認中"), cancel=False)

    # ------------------------------------------------------------------ recording (calibration and takes)
    def _countdown(self, sec, what):
        self.set.setValue("countdown", sec)
        self.after_count = what
        self.count = time.perf_counter() + sec
        self.last_beep = None
        self.refresh()

    def start_calib(self):
        self.stage.segs = self.stage.pose = None
        self._countdown(self.n_cd.value(), "calib")

    def toggle_record(self):
        if self.page != 2 and self.rec_mode is None:
            return
        if self.rec_mode == "take":
            self.finish_record()
        elif self.count:
            self.count, self.after_count = 0, None
            self.stage.big = ""
            self.refresh()
        elif self.live and self.rec_mode is None and not self.job:
            if not self.live.calib and not ask(
                    self, T("キャリブレーションがまだです"), T("このまま録画しますか?\n解析する前に、Kinectを動かさずにキャリブレーションを行う必要があります。")):
                return
            self._countdown(self.n_cd2.value(), "take")

    def _begin(self, what):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if what == "calib":
            shutil.rmtree(DATA / "calib_rec", ignore_errors=True)      # leftovers of a failed attempt
            d = DATA / "calib_rec" / stamp
        else:
            n = "".join(c for c in self.e_name.text().strip() if c not in '\\/:*?"<>|.')
            d = DATA / "takes" / (stamp + ("_" + n if n else ""))
        free = shutil.disk_usage(DATA).free / 1e9
        if free < 5:
            QMessageBox.warning(self, T("空き容量不足"), T("ディスクの空きが{free:.1f}GBしかありません。10GB以上空けてください。", free=free))
            self.refresh()
            return
        r = self.live.rig
        try:
            rec = Recorder(d, r.cams, r.serials, r.kind)
        except OSError as e:
            QMessageBox.warning(self, T("録画を開始できません"), str(e))
            self.refresh()
            return
        self.live.record(rec)
        self.rec_remote = []
        for s in getattr(r, "subs", []):
            rid = ("calib_" if what == "calib" else "") + d.name
            s.record(rid)
            self.rec_remote.append(dict(id=s.id, name=s.name, rid=rid, base=s.base, n=len(s.cams), fit=None, done=False))
        if self.rec_remote:
            _remote(d, self.rec_remote)
        self.rec_mode, self.rec_t0, self.rec_dir = what, time.perf_counter(), d
        if what == "take" and self._music_file():
            from .music import Player, save_info
            try:
                self.rec_music = Player(self._music_file())
                t0 = self.rec_music.play(0)
                save_info(d, self._music_file(), t0, self.rec_music.length)
            except Exception:
                log(traceback.format_exc())
                self.rec_music = None
        if what == "take":
            self.face_events = [(time.perf_counter(), self.kexpr.target)]
            if self.mic:
                from .audio import Recording
                try:
                    self.voice_rec = Recording(d)
                except OSError:
                    self.voice_rec = None
        self.rec_len = self.n_len.value() if what == "calib" else 1e9
        self.refresh()

    def finish_record(self):
        what, self.rec_mode = self.rec_mode, None
        mu, self.rec_music = getattr(self, "rec_music", None), None
        if mu:
            mu.close()
            from .music import keep_copy
            threading.Thread(target=keep_copy, args=(self.rec_dir,), daemon=True).start()
        if self.face_events is not None:
            ev, self.face_events = self.face_events, None
            try:
                (self.rec_dir / "face_keys.json").write_text(json.dumps(ev), encoding="utf-8")
            except OSError:
                pass
        vr, self.voice_rec = self.voice_rec, None
        if vr:
            vr.close()
        rec = self.live.recorder
        gone = self.live.broken()
        m = self.live.stop_record()
        self.stage.big = ""
        if rec and rec.error:
            QMessageBox.warning(self, T("録画エラー"), T("書き込みに失敗しました: ") + rec.error)
            self.refresh()
            return
        d = self.rec_dir
        subs = {s.id: s for s in getattr(self.live.rig, "subs", [])}
        if not self.rec_remote:
            self._after_record(what, d, rec, gone, m, [])
            return
        entries = self.rec_remote

        def work(say, stop):
            bad = []
            for e in entries:
                s = subs.get(e["id"])
                say(T("サブPC「{name}」の録画を止めています", name=e["name"]), 0)
                res = s.stop_record(e["rid"]) if s else None
                if s:
                    e["fit"] = s.fit()
                if res is None:
                    bad.append(e["name"])
                    continue
                try:
                    s.pull(e["rid"], d, e["base"], e["fit"], say, stop)
                    e["done"] = True
                except Exception:
                    log(traceback.format_exc())
                    bad.append(e["name"])
            _remote(d, entries)
            return bad
        self.run_job(work, lambda bad: self._after_record(what, d, rec, gone, m, bad), T("サブPCから録画を受け取り中"))

    def _after_record(self, what, d, rec, gone, m, bad):
        if what == "calib":
            if bad:
                self.l_cal.setText("")
                self.refresh()
                QMessageBox.warning(self, T("サブPCの録画を受け取れませんでした"),
                                    T("サブPC「{names}」から録画を受け取れなかったため、キャリブレーションを計算できません。サブPCとの接続を確認して、もう一度行ってください。", names=", ".join(bad)))
                return
            if gone:
                self.l_cal.setText("")
                self.refresh()
                QMessageBox.warning(self, T("Kinectの接続が切れました"), T("録画中にカメラ{v0}の映像が途切れたため、計算できません。映像が戻ってから、もう一度行ってください。", v0=', '.join(map(str, gone))) + "\n\n" + USB_HELP)
                return
            self._process_calib(d)
            return
        if m is not None:
            m.save(d / "motion_live.npz")
        if self.live.calib:
            self.live.calib.save(d / "calibration.json")
        lost = rec.lost if rec else 0
        self.l_rec.setText(T("保存しました: {v0}", v0=d.name) + (T("\n書き込みが追いつかず{lost}枚を失いました。SSDに保存してください。", lost=lost) if lost else ""))
        if gone:
            self.l_rec.setText(self.l_rec.msg + "\n" + T("録画中にカメラ{v0}の映像が途切れました。", v0=', '.join(map(str, gone))))
        if bad:
            self.l_rec.setText(self.l_rec.msg + "\n" + T("サブPC「{names}」の録画はまだ届いていません。「4 解析」で受け取れます。", names=", ".join(bad)))
        cls(self.l_rec, "warn" if lost or gone or bad else "ok")
        self.e_name.clear()
        self.take = None
        self.go(3)
        self.takes.setCurrentRow(0)

    def pull_pending(self):
        """Fetch a sub PC's part of a recording that could not be copied right after recording."""
        subs = {s.id: s for s in getattr(self.live.rig, "subs", [])} if self.live else {}
        d = self.take.dir
        entries = _remote(d)
        todo = [e for e in entries if not e.get("done") and e["id"] in subs]
        if not todo:
            return
        self.take.close()

        def work(say, stop):
            for e in todo:
                s = subs[e["id"]]
                s.pull(e["rid"], d, e["base"], e["fit"] or s.fit(), say, stop)
                e["done"] = True
                _remote(d, entries)
            return True

        def ok(_):
            self.take = None
            self.list_takes()
        self.run_job(work, ok, T("サブPCから録画を受け取り中"))

    def _process_calib(self, d):
        path = self.calib_path()
        upper, height = self.c_upper.isChecked(), self.n_height.value() / 100

        def work(say, stop):
            t = Take(d)
            try:
                det = detect_take(t, "best", say, stop)
                return None if det is None else calibrate_take(t, det, say, upper, height)
            finally:
                t.close()

        def ok(c):
            c.save(path)
            self.calib = c
            if self.live:
                self.live.set_calib(c)
            shutil.rmtree(d, ignore_errors=True)           # this app's own temporary recording
        self.run_job(work, ok, T("キャリブレーションを計算中"))

    def _calib_text(self):
        c = self.live.calib if self.live else None
        if not c:
            self.l_cal.setText(T("先に「1 接続」を済ませてください。") if not self.live else T("まだキャリブレーションしていません。"))
            cls(self.l_cal, "p")
            return
        px = max(c.stats["px"])
        cams = np.array(c.stats["cams"])
        n = len(cams)
        d = ", ".join(f"{a + 1}–{b + 1}: {np.linalg.norm(cams[a] - cams[b]):.2f}m" for a in range(n) for b in range(a + 1, n))
        if n == 1:
            ok = c.stats["floor"] or c.stats.get("upper")
            self.l_cal.setText((T("床の位置を測りました。") if c.stats["floor"] else T("床が見えないため、床の高さは身長から推定しました。") if ok else T("床を見つけられませんでした。床が写る角度にして、やり直してください。"))
                               + T("\n\nKinectの高さ: {v0:.2f}m\n\n実際の高さと大きく違う場合は、やり直してください。", v0=cams[0][1]))
            cls(self.l_cal, "ok" if ok else "warn")
            return
        if n > 4:                                          # too many pairs to read: neighbours only
            d = ", ".join(f"{a + 1}–{(a + 1) % n + 1}: {np.linalg.norm(cams[a] - cams[(a + 1) % n]):.2f}m" for a in range(n))
        est = c.stats.get("upper") and not c.stats["floor"]       # floor taken from the height: fine
        good = px < 6 and (c.stats["floor"] or est)
        t = (T("良好です。") if good else T("ずれが大きめです。やり直しをおすすめします。") if px >= 6 else T("床を見つけられませんでした。床が写る角度にして、やり直してください。"))
        if est and px < 6:
            t = t + "\n" + T("床が見えないため、床の高さは身長から推定しました。")
        self.l_cal.setText(T("{t}\n\nずれ: {px:.1f}px\nカメラ間の距離 {d}\n\n実際の距離と大きく違う場合は、やり直してください。", t=t, px=px, d=d))
        cls(self.l_cal, "ok" if good else "warn")

    def _live_smooth(self):
        self.set.setValue("live_smooth", self.s_live.value())
        if self.live:
            self.live.smooth = self.s_live.value() / 10

    def _vmc(self, on):
        self.set.setValue("vmc_host", self.e_host.text())
        self.set.setValue("vmc_port", self.n_port.value())
        self.e_host.setEnabled(not on)
        self.n_port.setEnabled(not on)
        if self.live:
            old, self.live.vmc = self.live.vmc, VMCSender(self.e_host.text().strip(), self.n_port.value()) if on else None
            if old:
                old.close()

    # ------------------------------------------------------------------ 4 solve
    def list_takes(self, select=True):
        cur = self.take.dir.name if self.take else None
        self.takes.blockSignals(True)
        self.takes.clear()
        for d in sorted((DATA / "takes").iterdir(), reverse=True):
            if (d / "take.json").exists():
                n = d.name
                t = f"{n[4:6]}/{n[6:8]} {n[9:11]}:{n[11:13]}  {n[16:]}" if n[:8].isdigit() else n
                k = 1 + sum((d / f"motion_p{j}.npz").exists() for j in range(2, 5))
                it = QListWidgetItem(t.strip() + ((T("   解析済み") + (T(" ({v0}人)", v0=k) if k > 1 else ""))
                                                  if (d / "motion.npz").exists() else ""))
                it.setData(Qt.UserRole, str(d))
                self.takes.addItem(it)
                if n == cur:
                    self.takes.setCurrentItem(it)
        self.takes.blockSignals(False)
        if select and self.takes.currentRow() < 0 and self.takes.count():
            self.takes.setCurrentRow(0)

    def open_take(self):
        it = self.takes.currentItem()
        self._music_stop()
        if self.take:
            self.take.close()
        self.take, self.motion, self.P = None, None, None
        self.motions, self.Ps = [], []
        self.stage.poses, self.stage.labels = [], []
        self.playing = False
        self.pending = []
        if it:
            d = Path(it.data(Qt.UserRole))
            try:
                self.take = Take(d)
                self.set_views(len(self.take.cams))
                a, b = self.take.span
                gb = sum(f.stat().st_size for f in d.glob("cam*.bin")) / 1e9
                self.pending = [e for e in _remote(d) if not e.get("done")]
                self.take_info = T("長さ {v0:.1f}秒 / {v1}台 / {gb:.2f}GB", v0=b - a, v1=len(self.take.cams), gb=gb)
                self.l_take.setText(self.take_info)
                f = next((x for x in (d / "motion.npz", d / "motion_live.npz") if x.exists()), None)
                self.motion_file = f
                if self._take_music():
                    self.take_info += "\n" + T("♪ 曲を流して撮影した録画です")
                    self.l_take.setText(self.take_info)
                if f:
                    more = [Motion.load(d / f"motion_p{k}.npz") for k in range(2, 5)
                            if f.name == "motion.npz" and (d / f"motion_p{k}.npz").exists()]
                    self.set_motion(Motion.load(f), more)
                    if f.name == "motion_live.npz":
                        self.l_take.setText(self.l_take.msg + T("\n表示中はリアルタイムの結果です。解析すると精度が上がります。"))
                if self.pending:
                    self.l_take.setText(self.l_take.msg + "\n" + T("サブPC「{names}」の録画がまだ届いていません。メインPCとサブPCを接続した状態で「サブPCから録画を受け取る」を押してください。",
                                                                     names=", ".join(e["name"] for e in self.pending)))
                    cls(self.l_take, "warn")
                else:
                    cls(self.l_take, "p")
            except Exception as e:
                log(traceback.format_exc())
                self.l_take.setText(T("読み込めませんでした: {e}", e=e))
        self.tl_box.setVisible(self.page >= 3 and self.motion is not None)
        for c in self.cv:
            c.show_frame(None)
        self.refresh()

    def take_calib(self):
        """Calibration stored with the take, else the current one for the same sensors."""
        f = self.take.dir / "calibration.json"
        g = DATA / ("calibration_demo.json" if self.take.kind == "demo" else "calibration.json")
        for p in (f, g):
            if p.exists():
                c = Calib.load(p)
                if c.select(self.take.meta["serials"]):
                    return c.select(self.take.meta["serials"])
        return None

    def set_motion(self, m, more=()):
        self.motion, self.P = m, m.positions()
        self.motions = [m] + list(more)
        self.Ps = [self.P] + [x.positions() for x in more]
        self.mcal = self.take_calib()
        self.tl.set_length(len(m), m.fps)
        self.seek(0)
        self._range_text()

    def start_solve(self):
        c = self.take_calib()
        if c is None:
            QMessageBox.warning(self, T("キャリブレーションがありません"), T("この録画と同じKinect配置のまま「2 キャリブレーション」を行ってから、もう一度解析してください。"))
            return
        take, sm, ft = self.take, self.s_smooth.value() / 10, self.c_foot.isChecked()
        upper, height, legs = self.c_upper.isChecked(), self.n_height.value() / 100, self.leg_pose()
        use_cam = self.c_face.isChecked()
        fingers = self.c_hands2.isChecked()
        npeople = self.n_people2.value()
        self.set.setValue("smooth", self.s_smooth.value())
        self.playing = False

        from .hands import solve_hands

        def work_people(say, stop):
            from .process import detect_take_multi, solve_people
            from .face import solve_face
            md = detect_take_multi(take, "best", say, stop, maxp=npeople)
            if md is None:
                return None
            res = solve_people(take, md, c, 30., sm, ft, say, stop, npeople, upper, height, legs)
            if res is None:
                return None
            ms = []
            for k, (m, det) in enumerate(res):
                try:
                    m.face = solve_face(take, det, m, c, use_cam, say, stop, extras=k == 0)
                except Exception:
                    log(traceback.format_exc())
                if fingers:
                    try:
                        solve_hands(take, det, m, c, say, stop, cache=take.dir / f"hands_p{k + 1}.npz")
                    except Exception:
                        log(traceback.format_exc())
                ms.append(m)
            for j in range(2, 5):
                (take.dir / f"motion_p{j}.npz").unlink(missing_ok=True)
            for k, m in enumerate(ms):
                m.save(take.dir / ("motion.npz" if k == 0 else f"motion_p{k + 1}.npz"))
            c.save(take.dir / "calibration.json")
            return ms

        def work(say, stop):
            if npeople > 1:
                return work_people(say, stop)
            det = detect_take(take, "best", say, stop)
            if det is None:
                return None
            m = solve_motion(take, det, c, 30., sm, ft, progress=say, upper=upper, height=height, legs=legs)
            try:
                from .face import solve_face
                m.face = solve_face(take, det, m, c, use_cam, say, stop)
            except Exception:
                log(traceback.format_exc())
            if fingers:
                try:
                    solve_hands(take, det, m, c, say, stop, cache=take.dir / "hands.npz")
                except Exception:
                    log(traceback.format_exc())
            for j in range(2, 5):
                (take.dir / f"motion_p{j}.npz").unlink(missing_ok=True)
            m.save(take.dir / "motion.npz")
            c.save(take.dir / "calibration.json")
            return [m]

        def ok(ms):
            self.motion_file = take.dir / "motion.npz"
            self.set_motion(ms[0], ms[1:])
            self.l_take.setText(self.take_info + T("\n解析が終わりました。") +
                                (T("\n{v0}人のモーションができました。", v0=len(ms)) if len(ms) > 1 else ""))
            self.list_takes()
            self.tl_box.show()
            self.playing, self.t_play = True, time.perf_counter()
        self.run_job(work, ok, T("解析中"))

    def open_take_dir(self):
        if self.take:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.take.dir)))

    def delete_take(self):
        if not self.take or self.job:
            return
        d = self.take.dir
        if not ask(self, T("録画を削除"), T("「{v0}」を削除しますか?\n録画と解析結果が完全に消え、元に戻せません。", v0=d.name)):
            return
        self.take.close()
        self.take, self.motion = None, None
        if d.parent == DATA / "takes":
            shutil.rmtree(d, ignore_errors=True)
        self.list_takes()
        self.open_take()

    # ------------------------------------------------------------------ playback
    def _take_music(self):
        """(music file or None, start moment) of the open recording, if it was made with music."""
        if self.take is None:
            return None
        from .music import load_info
        return load_info(self.take.dir)

    def _music_stop(self):
        mp = getattr(self, "mplay", None)
        if mp:
            mp.stop()
        self.m_wait = None

    def _music_sync(self):
        """Plays the take's music from the moment shown (or waits for it to begin)."""
        self._music_stop()
        if not (self.playing and self.motion is not None and self.c_mplay.isChecked()):
            return
        mu = self._take_music()
        if not mu or mu[0] is None:
            return
        mp = getattr(self, "mplay", None)
        if mp is None or mp.path != str(mu[0]):
            if mp:
                mp.close()
            from .music import Player
            try:
                mp = self.mplay = Player(mu[0])
            except Exception:
                log(traceback.format_exc())
                self.mplay = None
                return
        pos = self.take.span[0] + self.motion.t0 + self.frame / self.motion.fps - mu[1]
        if pos >= 0:
            mp.play(pos)
        else:
            self.m_wait = time.perf_counter() - pos

    def _music_play_toggled(self, on):
        self.set.setValue("music_play", "true" if on else "false")
        self._music_sync()

    def toggle_play(self):
        if self.motion is None or self.page < 3:
            return
        if self.frame >= self.tl.b:
            self.seek(self.tl.a)
        self.playing = not self.playing
        self.t_play = time.perf_counter() - (self.frame - self.tl.a) / self.motion.fps
        self._music_sync()

    def seek(self, f):
        self.frame = int(f)
        self.t_play = time.perf_counter() - (self.frame - self.tl.a) / self.motion.fps
        self._show_motion(True)
        if self.playing:
            self._music_sync()

    def _show_motion(self, pics):
        from .face import CHANNELS
        m, f = self.motion, self.frame
        ms = self.motions if len(self.motions) > 1 else [m]
        segs, poses, labels = [], [], []
        for pid, (mm, P) in enumerate(zip(ms, self.Ps if len(self.motions) > 1 else [self.P])):
            g = min(f, len(mm) - 1)
            fg = mm.fingers[g] if mm.fingers is not None else None
            segs += figure(mm.root[g], mm.R[g], mm.off, mm.body, P[g], fingers=fg)
            poses.append((pid, (mm.root[g], full_rotations(mm.R[g], fg), mm.body)))
            if len(ms) > 1:
                labels.append((P[g][B["Head"]] + [0, .38, 0], str(pid + 1)))
            mv = self._person_view(pid) if len(ms) > 1 else self.stage.model
            if mv is not None:
                mv.set_face(dict(zip(CHANNELS, mm.face[g])) if mm.face is not None else {})
        self.stage.segs = segs
        self.stage.pose = poses[0][1]
        self.stage.poses = poses if len(ms) > 1 else []
        self.stage.labels = labels
        c = self.mcal
        self.stage.cams = [(c.R[i], c.t[i]) for i in range(len(c.R))] if c else []
        self.stage.cloud = None
        self.stage.update()
        self.tl.set_frame(f)
        self.time_l.setText(self._time_text())
        if pics and self.take:
            t = self.take.span[0] + m.t0 + f / m.fps
            for i in range(min(len(self.take.cams), MAX_CAMS)):
                T = self.take.times(i)
                if not len(T):
                    continue
                fr = self.take.read(i, int(np.abs(T - t).argmin()), want_depth=False)
                rep = None
                if c is not None and m.X is not None:
                    rep = self.take.cams[i].project(m.X[f] @ c.R[i].T + c.t[i])
                self.cv[i].show_frame(decode(fr.jpeg), rep=rep)

    def _time_text(self):
        return T("{v0:6.2f} / {v1:.2f}秒", v0=self.frame / self.motion.fps, v1=len(self.motion) / self.motion.fps)

    def _range_text(self):
        if self.motion is None:
            self.l_range.setText(T("先に「4 解析」で録画を選んでください。"))
        else:
            a, b, f = self.tl.a, self.tl.b, self.motion.fps
            self.l_range.setText(T("範囲 {v0:.2f}〜{v1:.2f}秒({v2}フレーム)\nタイムライン両端のつまみで変更できます。", v0=a / f, v1=b / f, v2=b - a + 1))

    # ------------------------------------------------------------------ 5 export
    def blender(self):
        s = str(self.set.value("blender", ""))
        return s if s and Path(s).exists() else find_blender()

    def pick_blender(self):
        f, _ = QFileDialog.getOpenFileName(self, T("blender.exe を選択"), r"C:\Program Files", T("Blender (blender.exe);;すべて (*)"))
        if f:
            self.set.setValue("blender", f)
            self.go(4)

    def pick_pmx(self):
        f, _ = QFileDialog.getOpenFileName(self, T("PMXモデルを選択"), self.e_pmx.text(), T("MMDモデル (*.pmx)"))
        if f:
            self.e_pmx.setText(f)
            self.set.setValue("pmx", f)

    def export(self):
        kinds = [k for k, c in (("vmd", self.c_vmd), ("bvh", self.c_bvh), ("fbx", self.c_fbx)) if c.isChecked()]
        for k in ("vmd", "bvh", "fbx"):
            self.set.setValue("ex_" + k, "true" if k in kinds else "false")
        if not kinds:
            self.l_ex.setText(T("形式を1つ以上選んでください。"))
            return
        d = QFileDialog.getExistingDirectory(self, T("書き出し先のフォルダー"), str(self.set.value("out", str(Path.home()))))
        if d:
            self.set.setValue("out", d)
            self.export_to(Path(d), kinds)

    def export_to(self, d, kinds):
        ms = [x.cut(self.tl.a, self.tl.b + 1) for x in (self.motions or [self.motion])]
        name, pmx, legs, bl = self.take.dir.name, self.e_pmx.text().strip() or None, self.q_legs.currentData(), self.blender()
        vface = self.c_vface.isChecked()
        xf = self.c_xfing.isChecked()
        mu = self._take_music() if self.c_xmusic.isChecked() else None
        span0, moff = self.take.span[0], self.n_moff.value() / 1000.

        def work(say, _):
            done, bad = [], []
            if mu:
                from .music import align_frames
                if mu[0] is not None:
                    try:
                        dst = d / (name + mu[0].suffix.lower())
                        if not dst.exists():
                            shutil.copy2(mu[0], dst)
                        done.append(dst.name)
                    except OSError as e:
                        bad.append(str(e))
            jobs = [(k, j, m) for k in kinds for j, m in enumerate(ms)]
            for i, (k, j, m) in enumerate(jobs):
                say(T("{v0}を書き出し中", v0=k.upper()), (i + .2) / len(jobs))
                p = d / (f"{name}.{k}" if len(ms) == 1 else f"{name}_{j + 1}.{k}")     # one file per person
                st = 0
                if mu:                                       # the music's start becomes frame 0
                    st = align_frames(m, span0, mu[1], moff)
                    if st < 0:
                        m, st = m.cut(-st, len(m)), 0
                    elif k != "vmd" and st > 0:
                        m, st = m.pad(st, 0), 0
                try:
                    if k == "vmd":
                        write_vmd(m, p, pmx, legs, face=vface, fingers=xf, start=st)
                    elif k == "bvh":
                        write_bvh(m, p, fingers=xf)
                    else:
                        write_fbx(m, p, bl, fingers=xf)
                    done.append(p.name)
                except Exception as e:
                    log(traceback.format_exc())
                    bad.append(f"{k.upper()}: {e}")
            return done, bad

        def ok(r):
            done, bad = r
            self.l_ex.setText(((T("書き出しました:") + "\n" + "\n".join(done) + "\n") if done else "") + "\n".join(bad))
            cls(self.l_ex, "bad" if bad else "ok")
        self.run_job(work, ok, T("書き出し中"), cancel=False)

    # ------------------------------------------------------------------ heartbeat
    def _tick(self):
        self.tick_n += 1
        if self.model_job:
            self._model_done()
        now = time.perf_counter()
        if self.count:
            left = self.count - now
            if left <= 0:
                w, self.count, self.after_count, self.stage.big = self.after_count, 0, None, ""
                self._begin(w)
            else:
                n = int(np.ceil(left))
                if n != self.last_beep:
                    self.last_beep = n
                    QApplication.beep()
                self.stage.big = str(n)
                self.stage.update()
        if self.rec_mode:
            el = now - self.rec_t0
            if self.rec_mode == "calib":
                self.stage.big = f"{max(self.rec_len - el, 0):.0f}"
                self.l_cal.setText(T("録画中です。ゆっくり歩いてください。"))
                if el >= self.rec_len:
                    QApplication.beep()
                    self.finish_record()
            else:
                r = self.live.recorder
                self.l_rec.setText(T("録画中  {el:.1f}秒  /  {v1:.2f}GB", el=el, v1=r.bytes / 1000000000.0))
                cls(self.l_rec, "bad") if self.tick_n % 30 == 0 else None
                mu = getattr(self, "rec_music", None)
                if r.error:
                    self.finish_record()
                elif mu and self.c_music_end.isChecked() and mu.finished():
                    QApplication.beep()
                    self.finish_record()
        if self.live and self.live.error:
            e, self.live.error = self.live.error, None
            log(e)
            self.disconnect_rig()
            self.rec_mode, self.count = None, 0
            QMessageBox.warning(self, T("処理が停止しました"), e.strip().splitlines()[-1] + "\n" + T("詳しい内容は data/log.txt にあります。"))
        if self.page < 3:
            if self.live:
                self._show_live()
        elif self.playing and self.motion is not None:
            f = self.tl.a + int((now - self.t_play) * self.motion.fps)
            wrap = f > self.tl.b
            if wrap:
                f, self.t_play = self.tl.a, now
            self.frame = f
            self._show_motion(self.tick_n % 3 == 0)
            if wrap:
                self._music_sync()
            elif getattr(self, "m_wait", None) and now >= self.m_wait and getattr(self, "mplay", None):
                late, self.m_wait = now - self.m_wait, None
                self.mplay.play(max(0., late))
        elif getattr(self, "mplay", None) and self.mplay.playing:
            self._music_stop()
        self.play_b.setText(T("停止") if self.playing else T("再生"))
        if self.tick_n % 15 == 0:
            self._stat()
            if self.live and getattr(self.live, "server", None):
                self.l_conn.setText(self.live.server.status_text())
        if self.tick_n % 60 == 0:
            self._drain()

    def _show_live(self):
        l = self.live
        for i in range(len(l.rig.cams)):
            if (self.tick_n + i) % 2 == 0:
                v = l.view(i)
                st = l.rig.state[i]
                if v:
                    ppl = None
                    if l.people > 1:
                        ppl = getattr(self, "_people_views", {}).get(i) or [(u, s_, "") for _, u, s_ in v.get("people", [])]
                    self.cv[i].show_frame(v["img"], v["uv"], v["s"], note=now(st) or f"{l.fps_cam[i].fps:.0f} fps" + _framing(v["s"], self.c_upper.isChecked()),
                                          people=ppl)
        c, o = l.calib, l.latest()
        self.stage.cams = [(c.R[i], c.t[i]) for i in range(len(c.R))] if c else []
        if l.people > 1:
            self._live_people(l)
        else:
            self.stage.poses, self.stage.labels = [], []
            self.stage.segs = figure(o["root"], o["R"], o["off"], o["body"], fingers=o.get("fingers")) if o else None
            self.stage.pose = (o["root"], full_rotations(o["R"], o.get("fingers")), o["body"]) if o else None
            fw = self._face_now()
            if self.stage.model is not None:
                self.stage.model.set_face(fw)
            if l.vmc and o:
                l.vmc.send_face(fw)
        if c and self.c_cloud.isChecked() and not CamView.bones_only and self.tick_n % 2 == 0:
            P, C = [], []
            for i, cam in enumerate(l.rig.cams):
                v = l.view(i)
                if v:
                    p = cam.points(v["depth"], 4)
                    u = (cam.project(p) / 2).astype(int)
                    m = (u[:, 0] >= 0) & (u[:, 0] < 960) & (u[:, 1] >= 0) & (u[:, 1] < 540)
                    P.append((p[m] - c.t[i]) @ c.R[i])
                    C.append(v["img"][u[m, 1], u[m, 0]])
            self.stage.cloud = (np.concatenate(P), np.concatenate(C)) if P else None
        elif not self.c_cloud.isChecked():
            self.stage.cloud = None
        self.stage.update()

    def _live_people(self, l):
        """Several performers in the live view: figures or models, numbers, expressions, VMC faces."""
        from .face import compose
        outs = l.latest_all()
        segs = []
        for pid, o in sorted(outs.items()):
            segs += figure(o["root"], o["R"], o["off"], o["body"], fingers=o.get("fingers"))
        self.stage.segs = segs or None
        self.stage.poses = [(pid, (o["root"], full_rotations(o["R"], o.get("fingers")), o["body"]))
                            for pid, o in sorted(outs.items())]
        self.stage.pose = self.stage.poses[0][1] if self.stage.poses else None
        self.stage.labels = [(o["X"][I["head"]] + [0, .28, 0], str(pid + 1)) for pid, o in outs.items()
                             if np.isfinite(o["X"][I["head"]]).all()]
        with l.lock:
            fp = dict(l.face_people)
        for pid, o in outs.items():
            fw = self._face_now() if pid == 0 else compose(fp.get(pid, {}), {})     # keys and voice: the first person
            mv = self._person_view(pid)
            if mv is not None:
                mv.set_face(fw)
            s = l.sender(pid)
            if s:
                s.send_face(fw)
        self._people_views = {}
        for pid, o in outs.items():
            for cam, x in (o.get("views") or {}).items():
                self._people_views.setdefault(cam, []).append((x[0], x[1], str(pid + 1)))

    def _stat(self):
        l = self.live
        if not l:
            self.stat.setText(T("未接続"))
            return
        o = l.latest()
        if getattr(l, "server", None):
            fps = " / ".join(format(l.fps_cam[i].fps, ".0f") for i in range(len(l.rig.cams)))
            self.stat.setText(T("サブPC") + "\n" + T("Kinect {v0}台", v0=len(l.rig.cams)) + "\n" + T("撮影 {v0} fps", v0=fps))
            return
        t = [(T("デモ") if self.demo else T("Kinect {v0}台", v0=len(l.rig.cams)))]
        for s in getattr(l.rig, "subs", []):
            t.append(T("サブPC {name}: {link}", name=s.name, link=s.link_text))
        if self.net and not self.demo:
            t.append(f"AI: {self.net.device}")
        t.append(T("検出 {v0} fps", v0=' / '.join((format(l.fps_pose[i].fps, '.0f') for i in range(len(l.rig.cams))))))
        if o:
            t.append(T("遅れ {v0:.0f} ms", v0=o['delay'] * 1000.0))
        if l.people > 1:
            t.append(T("{v0}人を追跡中", v0=len(l.latest_all())))
        self.stat.setText("\n".join(t))

    def closeEvent(self, e):
        for mp in (getattr(self, "mplay", None), getattr(self, "rec_music", None)):
            if mp:
                mp.close()
        if self.mic:
            self.mic.close()
            self.mic = None
        if self.job:
            self.job.cancelled = True
            self.job.wait(4000)
        if self.live:
            if getattr(self.live, "server", None):
                self.live.server.close()
            self.live.close()
        e.accept()


def _remote(d, entries=None):
    """Read, or write, the sub PC parts of a recording kept in its take.json."""
    p = Path(d) / "take.json"
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if entries is None:
        return meta.get("remote", [])
    meta["remote"] = entries
    p.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def log(t):
    if not t:
        return
    try:
        with open(DATA / "log.txt", "a", encoding="utf-8") as f:
            f.write(time.strftime("[%Y-%m-%d %H:%M:%S]\n") + t + "\n")
    except OSError:
        pass


def main():
    sys.excepthook = lambda a, b, c: log("".join(traceback.format_exception(a, b, c)))
    app = QApplication(sys.argv)
    f = QFont("Yu Gothic UI")
    f.setFamilies(["Yu Gothic UI", "Meiryo UI", "Segoe UI", "Noto Sans CJK JP"])
    app.setFont(f)
    w = Main()
    w.show()
    if "--demo" in sys.argv:
        QTimer.singleShot(200, lambda: w.connect_rig(True))
    return app.exec()
