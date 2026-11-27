"""PyQt5 host app: parametric葫芦 3D model generator with OpenGL preview."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

import os

from gourd_geometry import GourdParams, export_obj, export_stl, revolve_mesh
from preview_mpl import GourdMplWidget

_USE_OPENGL = os.environ.get("HULU_USE_OPENGL", "").lower() in ("1", "true", "yes")
if _USE_OPENGL:
    try:
        from gl_widget import GourdGLWidget as _PreviewWidget
    except ImportError:
        _PreviewWidget = GourdMplWidget
else:
    _PreviewWidget = GourdMplWidget


def _spin(
    minimum: float,
    maximum: float,
    value: float,
    decimals: int = 1,
    step: float = 1.0,
) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(minimum, maximum)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setKeyboardTracking(False)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("葫芦 3D 模型生成器")
        self.resize(1100, 720)

        self.params = GourdParams()
        self.preview = _PreviewWidget()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_control_panel())
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 760])
        self.setCentralWidget(splitter)

        self._wire_cb.stateChanged.connect(lambda _: self.preview.set_wireframe(self._wire_cb.isChecked()))
        self._connect_param_signals()
        self._rebuild_mesh()

    def _build_control_panel(self) -> QWidget:
        root = QWidget()
        layout = QVBoxLayout(root)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        form_outer = QVBoxLayout(inner)

        size_box = QGroupBox("整体尺寸 (mm)")
        size_form = QFormLayout(size_box)
        self._height = _spin(60, 400, self.params.height, 1, 5)
        size_form.addRow("总高度", self._height)
        form_outer.addWidget(size_box)

        body_box = QGroupBox("球腹与细腰")
        body_form = QFormLayout(body_box)
        self._lower_r = _spin(10, 120, self.params.lower_radius, 1, 2)
        self._upper_r = _spin(10, 120, self.params.upper_radius, 1, 2)
        self._waist_r = _spin(5, 80, self.params.waist_radius, 1, 1)
        self._lower_c = _spin(0.12, 0.45, self.params.lower_center, 2, 0.02)
        self._upper_c = _spin(0.55, 0.88, self.params.upper_center, 2, 0.02)
        self._sharp = _spin(0.8, 6.0, self.params.waist_sharpness, 2, 0.1)
        body_form.addRow("下肚半径", self._lower_r)
        body_form.addRow("上肚半径", self._upper_r)
        body_form.addRow("细腰半径", self._waist_r)
        body_form.addRow("下肚位置 (0–1)", self._lower_c)
        body_form.addRow("上肚位置 (0–1)", self._upper_c)
        body_form.addRow("腰线锐度", self._sharp)
        form_outer.addWidget(body_box)

        neck_box = QGroupBox("瓶口 / 颈")
        neck_form = QFormLayout(neck_box)
        self._neck_r = _spin(2, 40, self.params.neck_radius, 1, 1)
        self._neck_len = _spin(5, 120, self.params.neck_length, 1, 2)
        neck_form.addRow("颈口半径", self._neck_r)
        neck_form.addRow("颈长", self._neck_len)
        form_outer.addWidget(neck_box)

        mesh_box = QGroupBox("网格精度")
        mesh_form = QFormLayout(mesh_box)
        self._radial = QSpinBox()
        self._radial.setRange(12, 128)
        self._radial.setValue(self.params.radial_segments)
        self._profile = QSpinBox()
        self._profile.setRange(24, 200)
        self._profile.setValue(self.params.profile_segments)
        mesh_form.addRow("圆周分段", self._radial)
        mesh_form.addRow("高度分段", self._profile)
        form_outer.addWidget(mesh_box)

        form_outer.addStretch(1)
        scroll.setWidget(inner)
        layout.addWidget(scroll)

        self._wire_cb = QCheckBox("线框预览")
        layout.addWidget(self._wire_cb)

        hint = QLabel("左键旋转 · 右键平移 · 滚轮缩放")
        hint.setStyleSheet("color: #666;")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("重置视角")
        reset_btn.clicked.connect(self.preview.reset_view)
        btn_row.addWidget(reset_btn)
        layout.addLayout(btn_row)

        export_row = QHBoxLayout()
        stl_btn = QPushButton("导出 STL")
        obj_btn = QPushButton("导出 OBJ")
        stl_btn.clicked.connect(self._export_stl)
        obj_btn.clicked.connect(self._export_obj)
        export_row.addWidget(stl_btn)
        export_row.addWidget(obj_btn)
        layout.addLayout(export_row)

        return root

    def _connect_param_signals(self) -> None:
        for w in (
            self._height,
            self._lower_r,
            self._upper_r,
            self._waist_r,
            self._lower_c,
            self._upper_c,
            self._sharp,
            self._neck_r,
            self._neck_len,
        ):
            w.valueChanged.connect(self._rebuild_mesh)
        self._radial.valueChanged.connect(self._rebuild_mesh)
        self._profile.valueChanged.connect(self._rebuild_mesh)

    def _read_params(self) -> GourdParams:
        return GourdParams(
            height=self._height.value(),
            lower_radius=self._lower_r.value(),
            upper_radius=self._upper_r.value(),
            waist_radius=self._waist_r.value(),
            neck_radius=self._neck_r.value(),
            neck_length=self._neck_len.value(),
            lower_center=self._lower_c.value(),
            upper_center=self._upper_c.value(),
            waist_sharpness=self._sharp.value(),
            radial_segments=self._radial.value(),
            profile_segments=self._profile.value(),
        ).clamp()

    def _rebuild_mesh(self) -> None:
        self.params = self._read_params()
        verts, faces = revolve_mesh(self.params)
        self.preview.set_mesh(verts, faces)
        self._last_verts, self._last_faces = verts, faces

    def _export_stl(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出 STL", "hulu.stl", "STL (*.stl)")
        if not path:
            return
        try:
            export_stl(path, self._last_verts, self._last_faces)
            QMessageBox.information(self, "导出成功", f"已保存:\n{path}")
        except OSError as e:
            QMessageBox.warning(self, "导出失败", str(e))

    def _export_obj(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出 OBJ", "hulu.obj", "OBJ (*.obj)")
        if not path:
            return
        try:
            export_obj(path, self._last_verts, self._last_faces)
            QMessageBox.information(self, "导出成功", f"已保存:\n{path}")
        except OSError as e:
            QMessageBox.warning(self, "导出失败", str(e))


def main() -> int:
    # Allow running from repo root or from this folder
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())