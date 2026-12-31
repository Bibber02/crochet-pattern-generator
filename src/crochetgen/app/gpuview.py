"""Drawing the 3D views with the graphics chip, so turning a toy is smooth on any screen size.

The pictures are those of ``stitchview.Canvas`` (same stitches, same light). A piece is sent to the
graphics chip once; after that a new view angle only changes a few numbers. Everything is
drawn out of sight and handed over as an ordinary picture, so the rest of the app does not
notice. Where this does not work (no driver, a remote desktop), ``gpu()`` gives None and the
processor draws instead. Setting CROCHET_NO_GPU=1 does the same.
"""

from __future__ import annotations

import atexit
import os

import numpy as np
from PySide6.QtCore import QCoreApplication, QSize
from PySide6.QtGui import (QGuiApplication, QImage, QMatrix3x3, QOffscreenSurface, QOpenGLContext, QSurfaceFormat,
                           QVector2D, QVector3D)

from ..stitchview import LIGHT, mesh_corners, patch_corners, relief

_VERTEX = """#version 120
attribute vec3 at; attribute vec3 out_; attribute vec3 colour;
attribute vec2 place; attribute vec3 across; attribute vec3 up;
uniform mat3 turn; uniform vec2 size; uniform float depth;
varying vec3 n; varying vec3 rgb; varying vec2 uv; varying vec3 a; varying vec3 b;
void main() {
    vec3 p = turn * at;
    gl_Position = vec4(p.x * size.x, p.z * size.y, p.y * depth, 1.0);
    n = turn * out_; a = turn * across; b = turn * up; rgb = colour; uv = place;
}
"""
_FRAGMENT = """#version 120
uniform sampler2D relief; uniform float clear; uniform vec3 light;
varying vec3 n; varying vec3 rgb; varying vec2 uv; varying vec3 a; varying vec3 b;
void main() {
    vec3 m = n.y > 0.0 ? -n : n;
    vec3 c = rgb;
    if (clear > 0.0) {
        vec3 r = texture2D(relief, uv).rgb;
        m = normalize(m) - clear * 3.2 * ((r.x - 0.5) * a + (r.y - 0.5) * b);
        c *= mix(1.0, r.z * 1.1, clear);
    }
    gl_FragColor = vec4(min(c * (0.40 + 0.70 * max(dot(normalize(m), light), 0.0)), 1.0), 1.0);
}
"""
_PARTS = (("at", 3), ("out_", 3), ("colour", 3), ("place", 2), ("across", 3), ("up", 3))
_FLOATS = sum(n for _, n in _PARTS)
_COLOR, _DEPTH, _DEPTH_TEST, _TRIANGLES, _FLOAT, _RENDERER = 0x4000, 0x100, 0x0B71, 4, 0x1406, 0x1F01


class Shape:
    """A piece on the graphics chip."""

    def __init__(self, data: np.ndarray, per_stitch: int, width: float):
        from PySide6.QtOpenGL import QOpenGLBuffer

        self.count, self.per_stitch, self.width = len(data), per_stitch, width  # width of a stitch, cm
        self.buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        raw = np.ascontiguousarray(data, np.float32).tobytes()
        if not self.buffer.create() or not self.buffer.bind():
            raise RuntimeError("no room on the graphics chip")
        self.buffer.allocate(raw, len(raw))
        self.buffer.release()


class Gpu:
    def __init__(self):
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture

        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        fmt.setVersion(2, 1)
        self.surface = QOffscreenSurface()
        self.surface.setFormat(fmt)
        self.surface.create()
        self.context = QOpenGLContext()
        self.context.setFormat(fmt)
        if not self.surface.isValid() or not self.context.create():
            raise RuntimeError("no OpenGL")
        self.target = self.program = self.texture = None
        with self:
            self.gl = self.context.functions()
            self.name = str(self.gl.glGetString(_RENDERER))
            if self.context.format().version() < (2, 1):
                raise RuntimeError(f"OpenGL is too old: {self.name}")
            self.program = QOpenGLShaderProgram()
            for kind, code in ((QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX), (QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT)):
                if not self.program.addShaderFromSourceCode(kind, code):
                    raise RuntimeError(self.program.log())
            for k, (name, _) in enumerate(_PARTS):
                self.program.bindAttributeLocation(name, k)
            if not self.program.link():
                raise RuntimeError(self.program.log())
            du, dv, shade = relief()
            tex = np.stack([du / 3.2 + 0.5, dv / 3.2 + 0.5, shade / 1.1, np.ones_like(du)], axis=-1)
            tex = np.ascontiguousarray(np.round(np.clip(tex, 0, 1) * 255), np.uint8)
            n = len(du)
            self.texture = QOpenGLTexture(QImage(tex.data, n, n, 4 * n, QImage.Format.Format_RGBA8888).copy())
            self.texture.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear)
            self.texture.setWrapMode(QOpenGLTexture.WrapMode.Repeat)

    def __enter__(self):
        if not self.context.makeCurrent(self.surface):
            raise RuntimeError("the graphics chip is gone")
        return self

    def __exit__(self, *exc):
        self.context.doneCurrent()
        return False

    def crochet(self, stitches, X, rgb) -> Shape:
        T, N, C, uv, across, up, width = patch_corners(stitches, X, rgb)
        each = T.shape[0] // max(len(stitches), 1) * 3
        side = [np.repeat(a, 3, axis=0) for a in (C, across, up)]
        data = np.hstack([T.reshape(-1, 3), N.reshape(-1, 3), side[0] / 255, uv.reshape(-1, 2), side[1], side[2]])
        with self:
            return Shape(data, each, width)

    def mesh(self, V, F, rgb) -> Shape:
        T, N, C = mesh_corners(V, F, rgb)
        data = np.zeros((3 * len(T), _FLOATS), np.float32)
        data[:, :3], data[:, 3:6], data[:, 6:9] = T.reshape(-1, 3), N.reshape(-1, 3), np.repeat(C, 3, axis=0) / 255
        with self:
            return Shape(data, 3, 0.0)

    def draw(self, shapes, w: int, h: int, turn, scale: float, radius: float) -> QImage:
        """A picture of ``shapes``: [(shape, how many of its stitches)]. The origin is in the middle, ``radius``
        around it holds everything, ``scale`` is in pixels per cm."""
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat

        with self:
            if self.target is None or self.target.size() != QSize(w, h):
                self.target = None
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
                fmt.setSamples(4)
                self.target = QOpenGLFramebufferObject(QSize(w, h), fmt)
                if not self.target.isValid():
                    self.target = None
                    raise RuntimeError("cannot draw a picture this size")
            gl, p = self.gl, self.program
            self.target.bind()
            gl.glViewport(0, 0, w, h)
            gl.glEnable(_DEPTH_TEST)
            gl.glClearColor(0, 0, 0, 0)
            gl.glClear(_COLOR | _DEPTH)
            p.bind()
            self.texture.bind(0)
            p.setUniformValue1i(p.uniformLocation("relief"), 0)
            p.setUniformValue(p.uniformLocation("turn"), QMatrix3x3([float(x) for x in np.asarray(turn).ravel()]))
            p.setUniformValue(p.uniformLocation("light"), QVector3D(*(float(x) for x in LIGHT)))
            p.setUniformValue(p.uniformLocation("size"), QVector2D(2 * scale / w, 2 * scale / h))
            p.setUniformValue1f(p.uniformLocation("depth"), 0.98 / radius)
            for shape, stitches in shapes:
                n = shape.count if stitches is None else min(stitches * shape.per_stitch, shape.count)
                if n <= 0:
                    continue
                clear = np.clip((shape.width * scale - 2.0) / 4.0, 0, 1)  # as in stitchview
                p.setUniformValue1f(p.uniformLocation("clear"), float(clear))
                shape.buffer.bind()
                at = 0
                for k, (_, size) in enumerate(_PARTS):
                    p.enableAttributeArray(k)
                    p.setAttributeBuffer(k, _FLOAT, 4 * at, size, 4 * _FLOATS)
                    at += size
                gl.glDrawArrays(_TRIANGLES, 0, n)
                shape.buffer.release()
            for k in range(len(_PARTS)):
                p.disableAttributeArray(k)
            p.release()
            self.target.release()
            return self.target.toImage()

    def free(self, shapes) -> None:
        try:
            with self:
                for s in shapes:
                    s.buffer.destroy()
        except RuntimeError:
            pass

    def close(self) -> None:
        try:
            with self:
                self.target = None
                if self.texture is not None:
                    self.texture.destroy()
                self.texture = self.program = None
        except RuntimeError:
            pass


_gpu: Gpu | None = None
_tried = False


def gpu() -> Gpu | None:
    """The graphics chip, or None when it cannot be used."""
    global _gpu, _tried
    if not _tried:
        _tried = True
        if os.environ.get("CROCHET_NO_GPU") or QGuiApplication.instance() is None:
            return None
        try:
            chip = Gpu()
            # some drivers accept everything and draw nothing: look at one triangle first
            V = np.array([[-1.0, 0, -1], [1, 0, -1], [0, 0, 1]])
            img = chip.draw([(chip.mesh(V, np.array([[0, 1, 2]]), (200, 100, 50)), None)], 32, 32, np.eye(3),
                            12.0, 2.0)
            c = img.pixelColor(16, 16)
            if not (c.alpha() == 255 and c.red() > c.green() > c.blue() > 0) or img.pixelColor(1, 1).alpha():
                raise RuntimeError("the test picture is wrong")
            _gpu = chip
            QCoreApplication.instance().aboutToQuit.connect(chip.close)
            atexit.register(chip.close)
        except Exception:  # any trouble: the processor can draw too
            _gpu = None
    return _gpu


def give_up() -> None:
    """The graphics chip failed while drawing: use the processor from now on."""
    global _gpu, _tried
    _gpu, _tried = None, True
