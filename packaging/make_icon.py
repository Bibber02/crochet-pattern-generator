"""Draw the app icon: packaging/icon.svg, icon.png, icon.ico and icon.icns.

It is the app's logo (src/crochetgen/data/logo.svg, or logo-small.svg up to 24 pixels) on a tile
in the top bar's colour, so it shows up on light and dark desktops. Run it again when the logo
changes. icon.svg is the vector version.
"""
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from crochetgen.app.theme import LOGO, paint_logo

TILE = "#191b20"  # the top bar
here = Path(__file__).parent


def share(size: int) -> float:
    """How much of the tile the logo fills: more when small, to stay readable."""
    return 0.82 if size <= 48 else 0.66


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
    logo = tile * share(size)
    p.translate((tile - logo) / 2, (tile - logo) / 2)
    paint_logo(p, QRectF(0, 0, logo, logo))
    p.end()
    return Image.frombytes("RGBA", (size, size), bytes(im.constBits()), "raw", "RGBA", im.bytesPerLine())


def save(name: str, sizes, margin: float = 0.0):
    """Every size is drawn on its own rather than shrunk from the largest, so small ones stay sharp."""
    images = [draw(s, margin) for s in sizes]
    images[-1].save(here / name, sizes=[(s, s) for s in sizes], append_images=images[:-1])


inset = 50 * (1 - share(1024))
(here / "icon.svg").write_text(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">\n'
    f'<rect width="100" height="100" rx="22" fill="{TILE}"/>\n'
    + LOGO.read_text(encoding="utf-8").replace(
        "<svg ", f'<svg x="{inset:g}" y="{inset:g}" width="{100 - 2 * inset:g}" height="{100 - 2 * inset:g}" ', 1)
    + "</svg>\n", encoding="utf-8")
draw(1024).save(here / "icon.png")
save("icon.ico", (16, 20, 24, 32, 40, 48, 64, 128, 256))
# Mac icons keep an empty border, so they match the size of the others in the Dock
mac = {s: draw(s, 0.098) for s in (32, 64, 128, 256, 512, 1024)}
mac[1024].save(here / "icon.icns", append_images=[mac[s] for s in (32, 64, 128, 256, 512)])
print("icons written")
