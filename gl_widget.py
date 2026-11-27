"""OpenGL preview widget for gourd mesh."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from OpenGL.GL import (
    GL_AMBIENT,
    GL_AMBIENT_AND_DIFFUSE,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHT1,
    GL_LIGHTING,
    GL_LINES,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_POSITION,
    GL_PROJECTION,
    GL_SHININESS,
    GL_SMOOTH,
    GL_SPECULAR,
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
    glMaterialfv,
    glMatrixMode,
    glNormal3fv,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glShadeModel,
    glTranslatef,
    glVertex3fv,
    glViewport,
    glColorMaterial,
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
        fmt.setSamples(8)
        fmt.setVersion(2, 1)
        QSurfaceFormat.setDefaultFormat(fmt)
        super().__init__(parent)
        self._vertices: Optional[np.ndarray] = None
        self._faces: Optional[np.ndarray] = None
        self._normals: Optional[np.ndarray] = None
        self._yaw = 58.0
        self._pitch = 8.0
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
            extent = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
            self._distance = max(extent, 50.0) * 1.85
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._show_wireframe = enabled
        self.update()

    def reset_view(self) -> None:
        self._yaw = 58.0
        self._pitch = 8.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        if self._vertices is not None and self._vertices.size:
            extent = float(np.max(self._vertices.max(axis=0) - self._vertices.min(axis=0)))
            self._distance = max(extent, 50.0) * 1.85
        self.update()

    def initializeGL(self) -> None:
        glClearColor(0.78, 0.82, 0.86, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_NORMALIZE)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glShadeModel(GL_SMOOTH)

        glLightfv(GL_LIGHT0, GL_POSITION, (0.4, 0.85, 1.2, 0.0))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.22, 0.22, 0.24, 1.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.92, 0.88, 0.82, 1.0))
        glLightfv(GL_LIGHT1, GL_POSITION, (-1.0, 0.3, 0.6, 0.0))
        glLightfv(GL_LIGHT1, GL_DIFFUSE, (0.35, 0.32, 0.30, 1.0))

        glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, (0.55, 0.42, 0.24, 1.0))
        glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, (0.88, 0.70, 0.45, 1.0))
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (0.12, 0.10, 0.08, 1.0))
        glMaterialfv(GL_FRONT_AND_BACK, GL_SHININESS, (18.0,))

    def resizeGL(self, w: int, h: int) -> None:
        glViewport(0, 0, max(1, w), max(1, h))
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = w / max(h, 1)
        gluPerspective(42.0, aspect, 1.0, 5000.0)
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

        if self._vertices is None or self._faces is None:
            return

        if self._show_wireframe:
            glDisable(GL_LIGHTING)
            glColor3f(0.36, 0.30, 0.22)
            glBegin(GL_LINES)
            step = max(1, len(self._faces) // 4000)
            for tri in self._faces[::step]:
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

    def _center_target(self) -> Tuple[float, float, float]:
        if self._vertices is None or not self._vertices.size:
            return 0.0, 90.0, 0.0
        mins = self._vertices.min(axis=0)
        maxs = self._vertices.max(axis=0)
        c = (mins + maxs) * 0.5
        return float(c[0]), float(c[1]), float(c[2])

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
            self._pan_x += delta.x() * 0.25
            self._pan_y -= delta.y() * 0.25
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        self._distance *= 0.9 if delta > 0 else 1.1
        self._distance = float(np.clip(self._distance, 40.0, 2500.0))
        self.update()