"""PyQt5 host app: parametric葫芦 3D model generator with OpenGL preview."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Type

import numpy as np


def _configure_pyqt_windows() -> None:
    """Use pip PyQt5's Qt DLLs/plugins (avoid mixing with Conda Library\\plugins)."""
    if sys.platform != "win32":
        return
    import PyQt5

    qt_root = Path(PyQt5.__file__).resolve().parent / "Qt5"
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(qt_root / "plugins" / "platforms")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(qt_root / "bin"))


_configure_pyqt_windows()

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

from gourd_geometry import GourdParams, export_obj, export_stl, revolve_mesh, waist_metrics
from preview_mpl import GourdMplWidget
from reference_fit import fit_gourd_params


def opengl_available() -> bool:
    try:
        import OpenGL.GL  # noqa: F401
        from gl_widget import GourdGLWidget  # noqa: F401

        return True
    except ImportError:
        return False


def _preview_widget_class() -> Type[QWidget]:
    """Prefer OpenGL; set HULU_USE_OPENGL=0 to force Matplotlib."""
    force_mpl = os.environ.get("HULU_USE_OPENGL", "").lower() in ("0", "false", "no")
    if not force_mpl and opengl_available():
        from gl_widget import GourdGLWidget

        return GourdGLWidget
    return GourdMplWidget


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
    def __init__(self, preview_cls: Type[QWidget]):
        super().__init__()
        self.setWindowTitle("葫芦 3D 模型生成器")
        self.resize(1100, 720)

        self.params = GourdParams.reference_photo_preset()
        self._preview_mpl_cls = GourdMplWidget
        self._preview_gl_cls: Optional[Type[QWidget]] = None
        if opengl_available():
            from gl_widget import GourdGLWidget

            self._preview_gl_cls = GourdGLWidget

        self._last_verts: Optional[np.ndarray] = None
        self._last_faces: Optional[np.ndarray] = None
        self.preview = preview_cls()

        self._splitter = QSplitter(Qt.Horizontal)
        self._splitter.addWidget(self._build_control_panel())
        self._splitter.addWidget(self.preview)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setSizes([340, 760])
        self.setCentralWidget(self._splitter)

        self._wire_cb.stateChanged.connect(lambda _: self.preview.set_wireframe(self._wire_cb.isChecked()))
        self._last_height = float(self.params.height)
        self._connect_param_signals()
        self._apply_params_to_ui(self.params)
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

        lower_box = QGroupBox("① 下肚（椭圆）")
        lower_form = QFormLayout(lower_box)
        self._lower_r = _spin(5, 200, self.params.lower_radius, 1, 2)
        self._lower_c = _spin(0.10, 0.45, self.params.lower_center, 2, 0.02)
        self._lower_st = _spin(0.70, 1.40, self.params.lower_stretch, 2, 0.02)
        lower_form.addRow("下肚半径", self._lower_r)
        lower_form.addRow("球心高度 (0–1)", self._lower_c)
        lower_form.addRow("角度深度", self._lower_st)
        form_outer.addWidget(lower_box)

        upper_box = QGroupBox("② 上肚（椭圆）")
        upper_form = QFormLayout(upper_box)
        self._upper_r = _spin(5, 200, self.params.upper_radius, 1, 2)
        self._upper_c = _spin(0.30, 0.75, self.params.upper_center, 2, 0.02)
        self._upper_st = _spin(0.70, 1.40, self.params.upper_stretch, 2, 0.02)
        self._upper_north = _spin(
            0.90, 2.40, getattr(self.params, "upper_north_stretch", 1.35), 2, 0.05
        )
        upper_form.addRow("上肚半径", self._upper_r)
        upper_form.addRow("球心高度 (0–1)", self._upper_c)
        upper_form.addRow("角度深度", self._upper_st)
        upper_form.addRow("北半球拉长", self._upper_north)
        form_outer.addWidget(upper_box)

        waist_box = QGroupBox("细腰（①∪②，断开时自动下移连接）")
        waist_form = QFormLayout(waist_box)
        self._waist_info = QLabel("—")
        self._waist_info.setStyleSheet("color: #444;")
        waist_form.addRow("实测细腰", self._waist_info)
        form_outer.addWidget(waist_box)

        preset_btn = QPushButton("参考实拍葫芦（默认）")
        preset_btn.clicked.connect(self._apply_decorative_preset)
        fit_btn = QPushButton("从图片拟合参数…")
        fit_btn.clicked.connect(self._fit_params_from_image)
        form_outer.addWidget(preset_btn)
        form_outer.addWidget(fit_btn)

        self._auto_center_cb = QCheckBox("自动球心（按半径摆放）")
        self._auto_center_cb.setChecked(self.params.auto_sphere_layout)
        self._auto_center_cb.stateChanged.connect(self._rebuild_mesh)
        form_outer.addWidget(self._auto_center_cb)

        self._auto_connect_cb = QCheckBox("自动连接（断开时上段下移）")
        self._auto_connect_cb.setChecked(getattr(self.params, "auto_connect", True))
        self._auto_connect_cb.setToolTip("上肚与下肚/颈脱节时，自动把上段下移直到重叠连接")
        self._auto_connect_cb.stateChanged.connect(self._rebuild_mesh)
        form_outer.addWidget(self._auto_connect_cb)

        neck_box = QGroupBox("③ 葫芦口 + 梗")
        neck_form = QFormLayout(neck_box)
        self._neck_r = _spin(1, 80, self.params.neck_radius, 1, 0.5)
        self._neck_top = _spin(1, 60, self.params.neck_top_radius, 1, 0.5)
        # 上限随总高放开，避免改高度等比放大时被 120 卡死
        self._neck_len = _spin(4, 200, self.params.neck_length, 1, 2)
        self._mouth_ratio = _spin(0.22, 0.65, getattr(self.params, "mouth_ratio", 0.42), 2, 0.02)
        neck_form.addRow("葫芦口半径", self._neck_r)
        neck_form.addRow("梗顶半径", self._neck_top)
        neck_form.addRow("口+梗总长", self._neck_len)
        neck_form.addRow("口段占比", self._mouth_ratio)
        form_outer.addWidget(neck_box)

        crop_box = QGroupBox("底部裁切")
        crop_form = QFormLayout(crop_box)
        self._bottom_crop = _spin(0.0, 0.25, getattr(self.params, "bottom_crop", 0.0), 2, 0.01)
        crop_form.addRow("裁切高度 (0–1)", self._bottom_crop)
        form_outer.addWidget(crop_box)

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

        self._gl_cb = QCheckBox("OpenGL 高清预览")
        self._gl_cb.setChecked(self._preview_gl_cls is not None and isinstance(self.preview, self._preview_gl_cls))
        self._gl_cb.setEnabled(self._preview_gl_cls is not None)
        if self._preview_gl_cls is None:
            self._gl_cb.setToolTip("需安装：pip install PyOpenGL PyOpenGL-accelerate")
        self._gl_cb.stateChanged.connect(self._on_toggle_opengl)
        layout.addWidget(self._gl_cb)

        hint = QLabel("左键旋转 · 右键平移 · 滚轮缩放")
        hint.setStyleSheet("color: #666;")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("重置视角")
        reset_btn.clicked.connect(self._reset_preview_view)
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

    def _mm_dimension_spins(self) -> tuple:
        return (self._lower_r, self._upper_r, self._neck_r, self._neck_top, self._neck_len)

    def _connect_param_signals(self) -> None:
        self._height.valueChanged.connect(self._on_height_changed)
        for w in (
            self._lower_r,
            self._upper_r,
            self._lower_c,
            self._upper_c,
            self._lower_st,
            self._upper_st,
            self._upper_north,
            self._neck_r,
            self._neck_top,
            self._neck_len,
            self._mouth_ratio,
            self._bottom_crop,
        ):
            w.valueChanged.connect(self._rebuild_mesh)
        self._radial.valueChanged.connect(self._rebuild_mesh)
        self._profile.valueChanged.connect(self._rebuild_mesh)

    def _on_height_changed(self, new_height: float) -> None:
        prev = self._last_height
        if prev > 1e-6 and abs(new_height - prev) > 1e-9:
            ratio = new_height / prev
            # 先放宽范围，再乘比例，避免 spin 上限截断导致非等比
            self._neck_len.setMaximum(max(200.0, new_height * 0.50))
            self._lower_r.setMaximum(max(200.0, new_height * 0.70))
            self._upper_r.setMaximum(max(200.0, new_height * 0.55))
            self._neck_r.setMaximum(max(80.0, new_height * 0.25))
            self._neck_top.setMaximum(max(60.0, new_height * 0.20))
            for w in self._mm_dimension_spins():
                w.blockSignals(True)
                w.setValue(w.value() * ratio)
                w.blockSignals(False)
        self._last_height = float(new_height)
        self._rebuild_mesh()

    def _read_params(self) -> GourdParams:
        return GourdParams(
            height=self._height.value(),
            lower_radius=self._lower_r.value(),
            upper_radius=self._upper_r.value(),
            neck_radius=self._neck_r.value(),
            neck_top_radius=self._neck_top.value(),
            neck_length=self._neck_len.value(),
            mouth_ratio=self._mouth_ratio.value(),
            lower_center=self._lower_c.value(),
            upper_center=self._upper_c.value(),
            lower_stretch=self._lower_st.value(),
            upper_stretch=self._upper_st.value(),
            upper_north_stretch=self._upper_north.value(),
            bottom_crop=self._bottom_crop.value(),
            auto_sphere_layout=self._auto_center_cb.isChecked(),
            auto_connect=self._auto_connect_cb.isChecked(),
            radial_segments=self._radial.value(),
            profile_segments=self._profile.value(),
        ).clamp()

    def _rebuild_mesh(self) -> None:
        self.params = self._read_params()
        # Sync values clamp()/auto_connect may rewrite.
        for w in (
            self._lower_c,
            self._upper_c,
            self._neck_len,
            self._neck_r,
            self._neck_top,
        ):
            w.blockSignals(True)
        try:
            self._lower_c.setValue(self.params.lower_center)
            self._upper_c.setValue(self.params.upper_center)
            self._neck_len.setValue(self.params.neck_length)
            self._neck_r.setValue(self.params.neck_radius)
            self._neck_top.setValue(self.params.neck_top_radius)
        finally:
            for w in (
                self._lower_c,
                self._upper_c,
                self._neck_len,
                self._neck_r,
                self._neck_top,
            ):
                w.blockSignals(False)
        verts, faces = revolve_mesh(self.params)
        self.preview.set_mesh(verts, faces)
        self._last_verts, self._last_faces = verts, faces
        wc, wr = waist_metrics(self.params)
        self._waist_info.setText(f"{wr:.1f} mm @ {wc:.2f}")

    def _reset_preview_view(self) -> None:
        self.preview.reset_view()

    def _on_toggle_opengl(self, _state: int) -> None:
        use_gl = self._gl_cb.isChecked()
        if self._preview_gl_cls is None:
            self._gl_cb.setChecked(False)
            return
        gl_type = self._preview_gl_cls
        currently_gl = type(self.preview).__name__ == gl_type.__name__
        if use_gl == currently_gl:
            return
        wire = self._wire_cb.isChecked()
        new_preview = gl_type() if use_gl else self._preview_mpl_cls()
        new_preview.set_wireframe(wire)
        if self._last_verts is not None and self._last_faces is not None:
            new_preview.set_mesh(self._last_verts, self._last_faces)
        idx = self._splitter.indexOf(self.preview)
        self._splitter.replaceWidget(idx, new_preview)
        self.preview.deleteLater()
        self.preview = new_preview
        new_preview.show()

    def _apply_params_to_ui(self, p: GourdParams) -> None:
        p = p.clamp()
        self.params = p
        self._height.blockSignals(True)
        self._auto_center_cb.blockSignals(True)
        self._auto_connect_cb.blockSignals(True)
        for w in (
            *self._mm_dimension_spins(),
            self._lower_c,
            self._upper_c,
            self._lower_st,
            self._upper_st,
            self._upper_north,
            self._mouth_ratio,
            self._bottom_crop,
            self._radial,
            self._profile,
        ):
            w.blockSignals(True)
        try:
            self._height.setValue(p.height)
            self._lower_r.setValue(p.lower_radius)
            self._upper_r.setValue(p.upper_radius)
            self._lower_c.setValue(p.lower_center)
            self._upper_c.setValue(p.upper_center)
            self._lower_st.setValue(p.lower_stretch)
            self._upper_st.setValue(p.upper_stretch)
            self._upper_north.setValue(getattr(p, "upper_north_stretch", 1.35))
            self._bottom_crop.setValue(p.bottom_crop)
            self._neck_r.setValue(p.neck_radius)
            self._neck_top.setValue(p.neck_top_radius)
            self._neck_len.setValue(p.neck_length)
            self._mouth_ratio.setValue(getattr(p, "mouth_ratio", 0.42))
            self._radial.setValue(p.radial_segments)
            self._profile.setValue(p.profile_segments)
            self._auto_center_cb.setChecked(p.auto_sphere_layout)
            self._auto_connect_cb.setChecked(p.auto_connect)
            self._last_height = float(p.height)
        finally:
            self._height.blockSignals(False)
            self._auto_center_cb.blockSignals(False)
            self._auto_connect_cb.blockSignals(False)
            for w in (
                *self._mm_dimension_spins(),
                self._lower_c,
                self._upper_c,
                self._lower_st,
                self._upper_st,
                self._upper_north,
                self._mouth_ratio,
                self._bottom_crop,
                self._radial,
                self._profile,
            ):
                w.blockSignals(False)
        self._rebuild_mesh()

    def _apply_decorative_preset(self) -> None:
        from reference_fit import fitted_photo_preset

        self._apply_params_to_ui(fitted_photo_preset())  # reads assets/fitted_params.json when present

    def _fit_params_from_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择葫芦参考图",
            str(Path(__file__).resolve().parent / "assets"),
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        try:
            p, err = fit_gourd_params(path, ref_height_mm=self._height.value())
        except (ValueError, RuntimeError) as e:
            QMessageBox.warning(self, "拟合失败", str(e))
            return
        self._apply_params_to_ui(p)
        QMessageBox.information(
            self,
            "拟合完成",
            f"已根据图片轮廓搜索参数（轮廓误差≈{err:.3f}，越小越好）。\n细腰由两球并集自然形成，可微调球心与半径。",
        )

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
    preview_cls = _preview_widget_class()
    win = MainWindow(preview_cls)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())