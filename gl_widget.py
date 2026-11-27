"""OpenGL preview widget for gourd mesh."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_LIGHT0,
    GL_LIGHTING,
    GL_LINES,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_POSITION,
    GL_PROJECTION,
    GL_SMOOTH,
    GL_TRIANGLES,
    glBegin,
    glClear,
    glClearColor,
    glColor3f,
    glDisable,
    glEnable,
    glEnd,
    glLightfv,
    glLoadIdentity,
    glMatrixMode,
    glNormal3fv,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glTranslatef,
    glVertex3fv,
    glViewport,
    glColorMaterial,
    glShadeModel,
)
from OpenGL.GLU import gluLookAt, gluPerspective
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtGui import QSurfaceFormat
from PyQt5.QtWidgets import QOpenGLWidget

from gourd_geometry import compute_vertex_normals


class GourdGLWidget(QOpenGLWidget):
    def __init__(self, parent=None):
        fmt = QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        QSurfaceFormat.setDefaultFormat(fmt)
        super().__init__(parent)
        self._vertices: Optional[np.ndarray] = None
        self._faces: Optional[np.ndarray] = None
        self._normals: Optional[np.ndarray] = None
        self._yaw = 25.0
        self._pitch = -12.0
        self._distance = 320.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._last_pos: Optional[QPoint] = None
        self._show_wireframe = False
        self.setMinimumSize(400, 400)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self._vertices = vertices
        self._faces = faces
        self._normals = compute_vertex_normals(vertices, faces)
        if vertices.size:
            ymin, ymax = float(vertices[:, 1].min()), float(vertices[:, 1].max())
            self._distance = max(ymax - ymin, 50.0) * 2.2
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._show_wireframe = enabled
        self.update()

    def reset_view(self) -> None:
        self._yaw = 25.0
        self._pitch = -12.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        if self._vertices is not None and self._vertices.size:
            ymin, ymax = float(self._vertices[:, 1].min()), float(self._vertices[:, 1].max())
            self._distance = max(ymax - ymin, 50.0) * 2.2
        self.update()

    def initializeGL(self) -> None:
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_NORMALIZE)
        glEnable(GL_COLOR_MATERIAL)
        glShadeModel(GL_SMOOTH)
        glLightfv(GL_LIGHT0, GL_POSITION, (1.2, 1.5, 2.0, 0.0))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.25, 0.25, 0.28, 1.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.85, 0.82, 0.78, 1.0))

    def resizeGL(self, w: int, h: int) -> None:
        glViewport(0, 0, max(1, w), max(1, h))
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = w / max(h, 1)
        gluPerspective(45.0, aspect, 1.0, 5000.0)
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self) -> None:
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        cx, cy, cz = self._center_target()
        gluLookAt(
            cx + self._distance * math.cos(math.radians(self._pitch)) * math.sin(math.radians(self._yaw)),
            cy + self._distance * math.sin(math.radians(self._pitch)),
            cz + self._distance * math.cos(math.radians(self._pitch)) * math.cos(math.radians(self._yaw)),
            cx,
            cy,
            cz,
            0.0,
            1.0,
            0.0,
        )
        glTranslatef(self._pan_x, self._pan_y, 0.0)

        self._draw_axes()
        if self._vertices is None or self._faces is None:
            return

        glPushMatrix()
        glColor3f(0.72, 0.55, 0.28)
        if self._show_wireframe:
            glDisable(GL_LIGHTING)
            glColor3f(0.4, 0.75, 0.95)
            glBegin(GL_LINES)
            for tri in self._faces:
                for i in range(3):
                    a, b = tri[i], tri[(i + 1) % 3]
                    glVertex3fv(self._vertices[a])
                    glVertex3fv(self._vertices[b])
            glEnd()
            glEnable(GL_LIGHTING)
        else:
            glBegin(GL_TRIANGLES)
            for tri in self._faces:
                for idx in tri:
                    if self._normals is not None:
                        glNormal3fv(self._normals[idx])
                    glVertex3fv(self._vertices[idx])
            glEnd()
        glPopMatrix()

    def _center_target(self) -> Tuple[float, float, float]:
        if self._vertices is None or not self._vertices.size:
            return 0.0, 90.0, 0.0
        mins = self._vertices.min(axis=0)
        maxs = self._vertices.max(axis=0)
        c = (mins + maxs) * 0.5
        return float(c[0]), float(c[1]), float(c[2])

    def _draw_axes(self) -> None:
        if self._vertices is None:
            return
        h = float(self._vertices[:, 1].max()) * 0.15
        glDisable(GL_LIGHTING)
        glBegin(GL_LINES)
        glColor3f(0.9, 0.35, 0.35)
        glVertex3f(0, 0, 0)
        glVertex3f(h, 0, 0)
        glColor3f(0.35, 0.9, 0.4)
        glVertex3f(0, 0, 0)
        glVertex3f(0, h * 3, 0)
        glColor3f(0.4, 0.5, 0.95)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, h)
        glEnd()
        glEnable(GL_LIGHTING)

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None:
            return
        delta = event.pos() - self._last_pos
        self._last_pos = event.pos()
        if event.buttons() & Qt.LeftButton:
            self._yaw += delta.x() * 0.4
            self._pitch += delta.y() * 0.35
            self._pitch = float(np.clip(self._pitch, -89.0, 89.0))
        elif event.buttons() & Qt.RightButton:
            self._pan_x += delta.x() * 0.3
            self._pan_y -= delta.y() * 0.3
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        self._distance *= 0.9 if delta > 0 else 1.1
        self._distance = float(np.clip(self._distance, 40.0, 2000.0))
        self.update()