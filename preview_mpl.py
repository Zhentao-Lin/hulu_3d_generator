"""Matplotlib 3D preview (no OpenGL required)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import LightSource
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PyQt5.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from gourd_geometry import compute_vertex_normals


class GourdMplWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._fig = Figure(figsize=(5, 5), facecolor="#c8d0d8")
        self._ax = self._fig.add_subplot(111, projection="3d", facecolor="#c8d0d8")
        self._canvas = FigureCanvas(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._canvas)
        self._vertices: Optional[np.ndarray] = None
        self._faces: Optional[np.ndarray] = None
        self._wireframe = False
        self._light = LightSource(azdeg=248, altdeg=42)

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self._vertices = vertices
        self._faces = faces
        self._redraw()

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = enabled
        self._redraw()

    def reset_view(self) -> None:
        if self._vertices is not None and self._vertices.size:
            self._set_axes_limits()
            self._ax.view_init(elev=8, azim=-58)
            self._canvas.draw_idle()

    def _style_axes(self) -> None:
        self._ax.set_facecolor("#c8d0d8")
        self._ax.set_axis_off()
        for pane in (self._ax.xaxis, self._ax.yaxis, self._ax.zaxis):
            pane.pane.fill = False
            pane.pane.set_edgecolor("none")

    def _set_axes_limits(self) -> None:
        v = self._vertices
        if v is None or not v.size:
            return
        mins, maxs = v.min(axis=0), v.max(axis=0)
        c = (mins + maxs) * 0.5
        r = float(np.max(maxs - mins) * 0.58)
        self._ax.set_xlim(c[0] - r, c[0] + r)
        self._ax.set_ylim(c[2] - r, c[2] + r)
        self._ax.set_zlim(c[1] - r, c[1] + r)
        self._ax.set_box_aspect((1, 1, 1))

    def _solid_mesh(self, v: np.ndarray, f: np.ndarray) -> None:
        step = max(1, len(f) // 6000)
        f_use = f[::step]
        tris = v[f_use]
        verts = tris.reshape(-1, 3)
        normals = compute_vertex_normals(v, f_use)
        face_normals = normals[f_use].mean(axis=1)
        face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-8)

        base = np.array([0.86, 0.72, 0.50])
        shaded = self._light.shade_normals(face_normals, base)
        mesh = Poly3DCollection(
            tris[:, :, [0, 2, 1]],
            facecolors=shaded,
            edgecolors=(0, 0, 0, 0),
            linewidths=0,
            antialiased=True,
        )
        self._ax.add_collection3d(mesh)

    def _wire_mesh(self, v: np.ndarray, f: np.ndarray) -> None:
        step = max(1, len(f) // 1200)
        for tri in f[::step]:
            loop = np.vstack([v[tri], v[tri[0]]])
            self._ax.plot(
                loop[:, 0],
                loop[:, 2],
                loop[:, 1],
                color="#5a4a32",
                lw=0.45,
                alpha=0.85,
            )

    def _redraw(self) -> None:
        self._ax.cla()
        self._style_axes()

        if self._vertices is None or self._faces is None:
            self._canvas.draw_idle()
            return

        v, f = self._vertices, self._faces
        if self._wireframe:
            self._wire_mesh(v, f)
        else:
            self._solid_mesh(v, f)

        self._set_axes_limits()
        self._ax.view_init(elev=8, azim=-58)
        self._canvas.draw_idle()