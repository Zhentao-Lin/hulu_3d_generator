"""Matplotlib 3D preview (no OpenGL required)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QSizePolicy, QVBoxLayout, QWidget


class GourdMplWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._fig = Figure(figsize=(5, 5), facecolor="#1e2329")
        self._ax = self._fig.add_subplot(111, projection="3d", facecolor="#1e2329")
        self._canvas = FigureCanvas(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._canvas)
        self._vertices: Optional[np.ndarray] = None
        self._faces: Optional[np.ndarray] = None
        self._wireframe = False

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
            self._ax.view_init(elev=-12, azim=25)
            self._canvas.draw_idle()

    def _set_axes_limits(self) -> None:
        v = self._vertices
        if v is None or not v.size:
            return
        mins, maxs = v.min(axis=0), v.max(axis=0)
        c = (mins + maxs) * 0.5
        r = float(np.max(maxs - mins) * 0.55)
        self._ax.set_xlim(c[0] - r, c[0] + r)
        self._ax.set_ylim(c[1] - r, c[1] + r)
        self._ax.set_zlim(c[2] - r, c[2] + r)

    def _redraw(self) -> None:
        self._ax.cla()
        self._ax.set_facecolor("#1e2329")
        self._ax.tick_params(colors="#8892a0")
        self._ax.xaxis.pane.fill = False
        self._ax.yaxis.pane.fill = False
        self._ax.zaxis.pane.fill = False

        if self._vertices is None or self._faces is None:
            self._canvas.draw_idle()
            return

        v, f = self._vertices, self._faces
        if self._wireframe:
            for tri in f[:: max(1, len(f) // 800)]:
                loop = np.vstack([v[tri], v[tri[0]]])
                self._ax.plot(loop[:, 0], loop[:, 2], loop[:, 1], color="#66c0f0", lw=0.35)
        else:
            step = max(1, len(f) // 2500)
            self._ax.plot_trisurf(
                v[:, 0],
                v[:, 2],
                v[:, 1],
                triangles=f[::step],
                color="#b88945",
                linewidth=0.05,
                edgecolor="#8a6a32",
                shade=True,
                antialiased=True,
            )

        self._set_axes_limits()
        self._ax.set_xlabel("X", color="#8892a0")
        self._ax.set_ylabel("Z", color="#8892a0")
        self._ax.set_zlabel("Y", color="#8892a0")
        self._ax.view_init(elev=-12, azim=25)
        self._canvas.draw_idle()