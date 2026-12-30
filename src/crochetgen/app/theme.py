"""The desktop workspace palette, controls and small resolution-independent icons."""

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QPushButton

ACCENT = "#ffad68"
TEXT = "#e3e6eb"
MUTED = "#a8b0bd"
CANVAS = "#202329"
LOGO = Path(__file__).parent.parent / "data" / "logo.svg"
LOGO_SMALL = LOGO.with_name("logo-small.svg")  # fewer strands, for 24 pixels and under

# Polylines on a 24-unit grid. Draw in Qt to keep the packaged app independent
# of external fonts and icon files. The logo is the exception: data/logo.svg.
_LINES = {
    "picture": ((3, 4, 21, 4, 21, 20, 3, 20, 3, 4), (3, 16, 9, 10, 15, 16, 18, 13, 21, 16), (16, 8, 16.5, 8)),
    "cube": ((12, 2, 21, 7, 21, 17, 12, 22, 3, 17, 3, 7, 12, 2), (3, 7, 12, 12, 21, 7), (12, 12, 12, 22)),
    "folder": ((2, 18, 2, 5, 9, 5, 11, 7, 20, 7, 20, 10), (2, 19, 5, 10, 22, 10, 19, 19, 2, 19)),
    "save": ((3, 3, 17, 3, 21, 7, 21, 21, 3, 21, 3, 3), (7, 3, 7, 9, 16, 9, 16, 3), (7, 21, 7, 14, 17, 14, 17, 21)),
    "page": ((5, 2, 14, 2, 20, 8, 20, 22, 5, 22, 5, 2), (14, 2, 14, 8, 20, 8), (9, 12, 16, 12), (9, 16, 15, 16)),
    "chart": ((3, 3, 21, 3, 21, 21, 3, 21, 3, 3), (9, 3, 9, 21), (15, 3, 15, 21), (3, 9, 21, 9), (3, 15, 21, 15)),
    "panel": ((2, 4, 22, 4, 22, 20, 2, 20, 2, 4), (15, 4, 15, 20)),
    "tune": ((3, 5, 7, 5), (11, 5, 21, 5), (3, 12, 14, 12), (18, 12, 21, 12), (3, 19, 6, 19), (10, 19, 21, 19)),
    "list": ((3, 5, 5, 5), (9, 5, 21, 5), (3, 12, 5, 12), (9, 12, 21, 12), (3, 19, 5, 19), (9, 19, 17, 19)),
    "down": ((6, 9, 12, 15, 18, 9),),
    "next": ((9, 6, 15, 12, 9, 18),),
    "back": ((15, 6, 9, 12, 15, 18),),
    "plus": ((5, 12, 19, 12), (12, 5, 12, 19)),
    "paint": ((3, 21, 5, 15, 17, 3, 21, 7, 9, 19, 3, 21), (14, 6, 18, 10), (5, 15, 9, 19)),
    "undo": ((9, 5, 3, 11, 9, 17), (3, 11, 15, 11, 19, 13, 21, 17, 21, 19)),
    "redo": ((15, 5, 21, 11, 15, 17), (21, 11, 9, 11, 5, 13, 3, 17, 3, 19)),
    "minus": ((5, 12, 19, 12),),
    "fit": ((3, 9, 3, 3, 9, 3), (15, 3, 21, 3, 21, 9), (3, 15, 3, 21, 9, 21), (15, 21, 21, 21, 21, 15)),
    "play": ((6, 3, 20, 12, 6, 21, 6, 3),),
    "copy": ((9, 9, 21, 9, 21, 21, 9, 21, 9, 9), (5, 15, 3, 15, 3, 3, 15, 3, 15, 5)),
    "yarn": ((4, 10, 13, 19), (7, 7, 16, 16), (11, 10, 16, 5), (14, 13, 19, 8), (17, 18, 20, 21, 23, 20)),
}
_CIRCLES = {"yarn": [(11, 11, 9)],
            "tune": [(9, 5, 2), (16, 12, 2), (8, 19, 2)]}


def icon(name: str, colour: str = TEXT) -> QIcon:
    result = QIcon()
    for mode, ink in ((QIcon.Mode.Normal, colour), (QIcon.Mode.Disabled, "#757d8b")):
        pix = QPixmap(72, 72)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(3, 3)
        p.setPen(QPen(QColor(ink), 1.85, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        for x, y, r in _CIRCLES.get(name, ()):
            p.drawEllipse(QPointF(x, y), r, r)
        for line in _LINES[name]:
            shape = QPolygonF([QPointF(x, y) for x, y in zip(line[::2], line[1::2])])
            if name == "play":
                p.setBrush(QColor(ink))
                p.drawPolygon(shape)
            else:
                p.drawPolyline(shape)
        p.end()
        result.addPixmap(pix, mode)
    return result


def paint_logo(p: QPainter, rect: QRectF):
    """Draw the app's logo, sharp at any size. The painter must not be scaled: small logos are simpler."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(LOGO_SMALL if rect.width() <= 24 else LOGO)).render(p, rect)


def logo(size: int, ratio: float = 1.0) -> QPixmap:
    """The logo for a screen with the given pixel ratio."""
    pix = QPixmap(round(size * ratio), round(size * ratio))
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    paint_logo(p, QRectF(pix.rect()))
    p.end()
    pix.setDevicePixelRatio(ratio)
    return pix


def button(title, symbol, tip="", *, primary=False):
    b = QPushButton(title)
    b.setIcon(icon(symbol, "#251d16" if primary else TEXT))
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if primary:
        b.setObjectName("primary")
    if tip:
        b.setToolTip(tip)
        if not title:
            b.setAccessibleName(tip)
    return b


def grid(p: QPainter, rect):
    """Subtle construction grid common to the image and model viewports."""
    p.fillRect(rect, QColor(CANVAS))
    for pitch, colour in ((32, "#292c32"), (160, "#30343b")):
        p.setPen(QColor(colour))
        for x in range((rect.width() // 2) % pitch, rect.width(), pitch):
            p.drawLine(x, 0, x, rect.height())
        for y in range((rect.height() // 2) % pitch, rect.height(), pitch):
            p.drawLine(0, y, rect.width(), y)


def apply_theme(window):
    if QApplication.style().objectName().lower() != "fusion":
        QApplication.setStyle("Fusion")
    pal = QApplication.palette()
    for role, colour in {
        "Window": "#2c2f36", "WindowText": TEXT, "Text": TEXT, "ButtonText": TEXT,
        "Base": "#202228", "AlternateBase": "#272a31", "Button": "#424650",
        "Highlight": "#416c9c", "HighlightedText": "#ffffff", "PlaceholderText": MUTED,
        "ToolTipBase": "#141519", "ToolTipText": TEXT, "Light": "#555a65", "Dark": "#17191d",
    }.items():
        pal.setColor(getattr(QPalette.ColorRole, role), QColor(colour))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor("#848b97"))
    QApplication.setPalette(pal)
    window.setStyleSheet(_STYLE)
    font = window.font()
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(10, font.pointSizeF()))
    window.setFont(font)
    app_icon = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        app_icon.addPixmap(logo(size))
    window.setWindowIcon(app_icon)


_STYLE = """
QWidget { selection-background-color: #416c9c; selection-color: white; }
QWidget#properties { background: #2c2f36; }
QWidget#job { background: #282b32; }
QLabel#jobMode { color: #ffba80; font-weight: 600; }
QWidget#paintboard { background: #202329; }
QSlider#overlay::groove:horizontal { height: 4px; border-radius: 2px; background: #545966; }
QSlider#overlay::sub-page:horizontal:enabled { background: #f6a965; border-radius: 2px; }
QSlider#overlay::handle:horizontal { width: 12px; margin: -4px 0; border-radius: 6px; background: #ffbc83; }
QSlider#overlay::handle:horizontal:disabled { background: #787e89; }
QLabel#yarnName { font-weight: 600; color: #f6f7fa; }
QLabel, QCheckBox { color: #e3e6eb; }
QLabel:disabled, QCheckBox:disabled { color: #9097a4; }
QWidget#top, QWidget#foot { background: #191b20; }
QWidget#top { border-bottom: 1px solid #101217; }
QWidget#foot { border-top: 1px solid #101217; }
QWidget#tools, QWidget#actions { background: #292c33; border-top: 1px solid #191b20; }
QWidget#heading { background: #26292f; border-bottom: 1px solid #191b20; }
QLabel#brand { font-size: 15px; font-weight: 600; color: #f6f7fa; }
QLabel#title { font-size: 23px; font-weight: 600; color: #f6f7fa; }
QLabel#subtle, QLabel#hint { color: #abb3c0; }
QLabel#hint { font-size: 12px; }
QLabel#notice { background: #493b31; color: #ffd3aa; padding: 5px 12px; }
QPushButton {
    padding: 5px 10px; min-height: 18px; border-radius: 4px;
    background: #40444e; border: 1px solid #4b505b; color: #ebedf2;
}
QPushButton:flat { background: transparent; border-color: transparent; }
QPushButton:hover { background: #505562; border-color: #666c79; }
QPushButton:pressed { background: #23252b; }
QPushButton:checked { background: #4b505c; color: white; border-color: #646a77; }
QPushButton:disabled { color: #808692; background: #2c2f36; border-color: #373a41; }
QPushButton#primary { background: #ffad68; border-color: #ffbc83; color: #261c16; font-weight: 600; padding: 7px 15px; }
QPushButton#primary:hover { background: #ffc08a; }
QPushButton#primary:pressed { background: #ea9250; }
QPushButton#primary:disabled { background: #40434a; color: #969ca7; border-color: #484c54; }
QPushButton#mode { background: transparent; color: #bdc3cf; border: 1px solid transparent; padding: 7px 14px; }
QPushButton#mode:hover { background: #343740; }
QPushButton#section {
    text-align: left; padding: 7px 10px; font-weight: 600; border-radius: 0;
    background: #353840; border: 1px solid #353840; border-top-color: #424650;
}
QPushButton#section:hover { background: #41454e; }
QComboBox, QLineEdit, QListWidget {
    background: #202329; color: #e1e4eb; border: 1px solid #454953;
    border-radius: 4px; min-height: 19px; padding: 4px 7px;
}
QComboBox:hover, QLineEdit:hover { border-color: #737b8a; }
QComboBox:disabled { background: #292c31; color: #9299a5; }
QComboBox QAbstractItemView { background: #30333b; color: #ebedf2; padding: 3px; outline: 0; }
QComboBox QAbstractItemView::item { padding: 5px; }
QCheckBox { spacing: 7px; min-height: 21px; }
QCheckBox::indicator { width: 16px; height: 16px; }
QCheckBox::indicator:unchecked { background: #202329; border: 1px solid #6e7480; border-radius: 3px; }
QCheckBox::indicator:unchecked:hover { border-color: #ffad68; }
QPushButton#mode:checked, QPushButton#type:checked, QPushButton#style:checked { background: #49433f; border-color: #ba8052; color: #ffc391; }
QPushButton#type:!checked { background: #22252b; color: #b9bfcb; }
QPushButton#type:hover { background: #474951; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus,
QPushButton#mode:focus, QPushButton#section:focus, QPushButton#primary:focus { border: 1px solid #ffad68; }
QSplitter::handle { background: #16181c; }
QSplitter::handle:hover { background: #ffad68; }
QTabWidget::pane, QScrollArea, QPlainTextEdit { border: none; }
QTabBar { background: #26292f; }
QTabBar::tab {
    background: #26292f; color: #aeb6c4; padding: 9px 13px; min-height: 18px;
    border-right: 1px solid #1b1d22; border-bottom: 2px solid transparent;
}
QTabBar::tab:hover { color: white; background: #343740; }
QTabBar::tab:selected { color: #fff; background: #353840; border-bottom-color: #ffad68; }
QPlainTextEdit { background: #202329; color: #dee2ea; padding: 6px; }
QProgressBar { border: none; background: #1b1d22; }
QProgressBar::chunk { background: #ffad68; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle { background: #575c68; border-radius: 4px; min-height: 24px; min-width: 24px; }
QScrollBar::handle:hover { background: #7e8594; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QToolTip { color: #f4f5f8; background: #17181d; padding: 5px; border: 1px solid #535964; }
"""
