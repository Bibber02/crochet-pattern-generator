"""Draw the app icon (a ball of yarn with a hook): packaging/icon.png, icon.ico and icon.icns."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
here = Path(__file__).parent
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
c, r = S * 0.46, S * 0.36
d.ellipse([c - r, c - r, c + r, c + r], fill=(214, 92, 120), outline=(150, 50, 80), width=18)
# yarn strands: arcs across the ball, clipped to it
ball = im
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
for i, off in enumerate((-0.6, -0.3, 0.0, 0.3, 0.6)):
    k = r * (1.0 - abs(off) * 0.4)
    box = [c - k * 1.6 + off * r, c - k, c + k * 0.4 + off * r, c + k]
    d.arc(box, -70, 70, fill=(250, 200, 210), width=22)
for off in (-0.45, 0.0, 0.45):
    box = [c - r * 0.95, c - r * 1.5 + off * r, c + r * 0.95, c + r * 0.5 + off * r]
    d.arc(box, 25, 155, fill=(170, 60, 95), width=16)
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).ellipse([c - r + 14, c - r + 14, c + r - 14, c + r - 14], fill=255)
ball.paste(im, (0, 0), Image.composite(im, Image.new("RGBA", (S, S)), mask).getchannel("A"))
im = ball
d = ImageDraw.Draw(im)
# loose end and hook
d.line([(c + r * 0.6, c + r * 0.75), (S * 0.80, S * 0.92), (S * 0.95, S * 0.86)], fill=(214, 92, 120), width=26,
       joint="curve")
d.line([(S * 0.62, S * 0.06), (S * 0.92, S * 0.70)], fill=(120, 130, 150), width=40)
d.arc([S * 0.55, S * 0.02, S * 0.69, S * 0.14], 160, 360, fill=(120, 130, 150), width=34)
im.save(here / "icon.png")
im.save(here / "icon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
im.save(here / "icon.icns")
print("icons written")
