"""Draw the app icon: packaging/icon.png, icon.ico and icon.icns.

It is the logo in the app's top bar (the "yarn" symbol in crochetgen/app/theme.py) on a tile in the
top bar's colour, so it shows up on light and dark desktops. Run it again when that logo changes.
"""
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from crochetgen.app.theme import ACCENT, paint_icon

TILE = "#191b20"  # the top bar
here = Path(__file__).parent


def draw(size: int, margin: float = 0.0) -> Image.Image:
    """The icon at one size; margin is the empty border as a share of the size."""
    im = QImage(size, size, QImage.Format.Format_RGBA8888)
    im.fill(Qt.GlobalColor.transparent)
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(size * margin, size * margin)
    tile = size * (1 - 2 * margin)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(TILE))
    p.drawRoundedRect(QRectF(0, 0, tile, tile), tile * 0.22, tile * 0.22)
    p.setBrush(Qt.BrushStyle.NoBrush)
    logo = tile * (0.88 if size <= 48 else 0.72)  # larger on the tile when small, to stay readable
    p.translate(tile / 2, tile / 2)
    p.scale(logo / 24, logo / 24)
    p.translate(-12.5, -11.5)  # the middle of the symbol, with its loose end
    paint_icon(p, "yarn", ACCENT)
    p.end()
    return Image.frombytes("RGBA", (size, size), bytes(im.constBits()), "raw", "RGBA", im.bytesPerLine())


def save(name: str, sizes, margin: float = 0.0):
    """Every size is drawn on its own rather than shrunk from the largest, so small ones stay sharp."""
    images = [draw(s, margin) for s in sizes]
    images[-1].save(here / name, sizes=[(s, s) for s in sizes], append_images=images[:-1])


draw(1024).save(here / "icon.png")
save("icon.ico", (16, 20, 24, 32, 40, 48, 64, 128, 256))
# Mac icons keep an empty border, so they match the size of the others in the Dock
mac = {s: draw(s, 0.098) for s in (32, 64, 128, 256, 512, 1024)}
mac[1024].save(here / "icon.icns", append_images=[mac[s] for s in (32, 64, 128, 256, 512)])
print("icons written")
