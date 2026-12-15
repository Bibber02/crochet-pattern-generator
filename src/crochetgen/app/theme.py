"""The app's look: one warm, calm style in a light and a dark version, following the computer's
own light or dark setting. Colours live in ``Theme``; ``apply`` sets the Fusion style, a palette
and a style sheet on the whole app, so dialogs match the window too.

The small pictures the style sheet needs (arrows, ticks) are drawn as SVG files in a temporary
folder when the theme is applied, so the app needs no extra data files.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette


@dataclass(frozen=True)
class Theme:
    dark: bool
    window: str  # behind everything
    surface: str  # cards, text views
    sunken: str  # inputs, the area around charts
    border: str
    border_strong: str
    text: str
    muted: str
    accent: str  # buttons to press next, selected things
    accent_hover: str
    accent_text: str
    accent_soft: str  # behind selected things
    danger: str
    mark: str  # the mustard thread: step numbers, small highlights
    mark_text: str


# "Craft shop": crisp paper white, deep teal like a good cotton yarn, and a mustard thread
LIGHT = Theme(dark=False, window="#eef2f1", surface="#ffffff", sunken="#f6f8f7", border="#d6dedb",
              border_strong="#aebbb7", text="#1d2928", muted="#5b6b68", accent="#0f6b66",
              accent_hover="#0a5551", accent_text="#ffffff", accent_soft="#dff0ed", danger="#b3412e",
              mark="#e2a826", mark_text="#2a2005")
DARK = Theme(dark=True, window="#121918", surface="#1a2322", sunken="#202b2a", border="#2e3b3a",
             border_strong="#465755", text="#e4ecea", muted="#9aaeaa", accent="#4fb3a9",
             accent_hover="#6cc7bd", accent_text="#0a1d1b", accent_soft="#1d3a37", danger="#ec8a75",
             mark="#e8b84a", mark_text="#2a2005")

current: Theme = LIGHT
_icon_dir: Path | None = None


def is_dark() -> bool:
    """The computer's light or dark setting; CROCHETGEN_THEME=light or dark chooses one instead."""
    forced = os.environ.get("CROCHETGEN_THEME", "").lower()
    if forced in ("light", "dark"):
        return forced == "dark"
    app = QGuiApplication.instance()
    if app is None:
        return False
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:  # Qt before 6.5
        return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


def _svg(name: str, body: str, size: int = 12) -> str:
    """Write a small SVG and return its path, written the way a style sheet wants it."""
    global _icon_dir
    if _icon_dir is None:
        _icon_dir = Path(tempfile.mkdtemp(prefix="crochet-theme-"))
    p = _icon_dir / f"{name}.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
                 f'viewBox="0 0 {size} {size}">{body}</svg>', encoding="utf-8")
    return p.as_posix()


def _icons(t: Theme) -> dict[str, str]:
    tag = "d" if t.dark else "l"
    line = 'fill="none" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
    return {
        "down": _svg(f"down-{tag}", f'<path d="M3 4.5 6 7.5 9 4.5" stroke="{t.muted}" {line}/>'),
        "up": _svg(f"up-{tag}", f'<path d="M3 7.5 6 4.5 9 7.5" stroke="{t.muted}" {line}/>'),
        "down_off": _svg(f"down-off-{tag}", f'<path d="M3 4.5 6 7.5 9 4.5" stroke="{t.border_strong}" {line}/>'),
        "up_off": _svg(f"up-off-{tag}", f'<path d="M3 7.5 6 4.5 9 7.5" stroke="{t.border_strong}" {line}/>'),
        "check": _svg(f"check-{tag}", f'<path d="M2.5 6.2 5 8.6 9.6 3.6" stroke="{t.accent_text}" '
                                       f'fill="none" stroke-width="1.9" stroke-linecap="round" '
                                       'stroke-linejoin="round"/>'),
        "dot": _svg(f"dot-{tag}", f'<circle cx="6" cy="6" r="3" fill="{t.accent_text}"/>'),
    }


def ui_font() -> QFont:
    """The computer's own interface font where it is a good one, else a clean sans serif."""
    families = set(QFontDatabase.families())
    for name in ("Segoe UI Variable Text", "Segoe UI", "SF Pro Text", ".AppleSystemUIFont", "Inter",
                 "Cantarell", "Noto Sans", "DejaVu Sans"):
        if name in families:
            f = QFont(name)
            break
    else:
        f = QFont()
    f.setPointSizeF(10)
    return f


def serif_family() -> str:
    """A book-like serif for titles, as in a printed pattern booklet."""
    families = set(QFontDatabase.families())
    for name in ("Georgia", "Cambria", "Charter", "Iowan Old Style", "Palatino", "Noto Serif", "DejaVu Serif"):
        if name in families:
            return f'"{name}"'
    return "serif"


def mono_font() -> QFont:
    families = set(QFontDatabase.families())
    for name in ("Cascadia Mono", "Consolas", "SF Mono", "Menlo", "JetBrains Mono", "DejaVu Sans Mono"):
        if name in families:
            f = QFont(name)
            break
    else:
        f = QFont("monospace")
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPointSizeF(10)
    return f


def palette(t: Theme) -> QPalette:
    p = QPalette()
    R, G = QPalette.ColorRole, QPalette.ColorGroup
    for role, col in ((R.Window, t.window), (R.WindowText, t.text), (R.Base, t.surface),
                      (R.AlternateBase, t.sunken), (R.Text, t.text), (R.Button, t.surface),
                      (R.ButtonText, t.text), (R.Highlight, t.accent), (R.HighlightedText, t.accent_text),
                      (R.ToolTipBase, t.text), (R.ToolTipText, t.surface), (R.PlaceholderText, t.muted),
                      (R.Link, t.accent), (R.Mid, t.border), (R.Midlight, t.sunken), (R.Dark, t.border_strong),
                      (R.Light, t.surface), (R.Shadow, t.border_strong), (R.BrightText, t.danger)):
        p.setColor(role, QColor(col))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G.Disabled, role, QColor(t.muted).darker(115) if not t.dark else QColor(t.border_strong))
    return p


def stylesheet(t: Theme) -> str:
    i = _icons(t)
    SERIF = serif_family()
    return f"""
QWidget {{ color: {t.text}; }}
QMainWindow, QDialog, QMessageBox {{ background: {t.window}; }}
QToolTip {{ background: {t.text}; color: {t.surface}; border: none; padding: 6px 8px; border-radius: 6px; }}

/* ---- the side with the settings ---- */
#sidebar {{ background: {t.surface}; border-right: 1px solid {t.border}; }}
#sidebar QScrollArea, #sidebarInner {{ background: transparent; border: none; }}
#appTitle {{ font-family: {SERIF}; font-size: 19pt; font-weight: 700; }}
#appSubtitle, QLabel[hint="true"] {{ color: {t.muted}; }}
#actionBar {{ background: {t.surface}; border-top: 1px solid {t.border}; }}
#status {{ color: {t.muted}; }}

/* ---- cards with a numbered step ---- */
#card {{ background: {t.surface}; border: 1.5px dashed {t.border_strong}; border-radius: 6px; }}
#sidebar #card {{ background: {t.sunken}; }}
#cardHeader {{ background: transparent; border: none; text-align: left; padding: 0; }}
#stepNumber {{ background: {t.mark}; color: {t.mark_text}; border-radius: 6px; font-weight: 700; }}
#cardTitle {{ font-family: {SERIF}; font-size: 12pt; font-weight: 700; }}
#cardSummary {{ color: {t.muted}; }}
#chevron {{ color: {t.muted}; }}

/* ---- buttons ---- */
QPushButton, QToolButton {{
    background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 5px;
    padding: 6px 14px; min-height: 20px;
}}
QPushButton:hover, QToolButton:hover {{ background: {t.sunken}; border-color: {t.muted}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {t.border}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.border_strong}; border-color: {t.border}; background: {t.surface}; }}
QPushButton:checked, QToolButton:checked {{ background: {t.accent_soft}; border-color: {t.accent}; color: {t.text}; }}
QPushButton:focus, QToolButton:focus {{ outline: none; }}
QPushButton[primary="true"] {{
    background: {t.accent}; color: {t.accent_text}; border: 1px solid {t.accent}; font-weight: 600;
}}
QPushButton[primary="true"]:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {t.border}; border-color: {t.border}; color: {t.muted}; }}
QPushButton[big="true"] {{ font-size: 12pt; padding: 10px 18px; border-radius: 6px; }}
QPushButton[flat="true"] {{ background: transparent; border: none; color: {t.accent}; padding: 4px 6px; }}
QPushButton[flat="true"]:hover {{ text-decoration: underline; }}
QPushButton[danger="true"] {{ color: {t.danger}; border-color: {t.danger}; }}
QPushButton[danger="true"]:hover {{ background: {t.sunken}; }}

/* ---- inputs ---- */
QLineEdit, QComboBox, QAbstractSpinBox {{
    background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 5px;
    padding: 5px 8px; min-height: 20px; selection-background-color: {t.accent}; selection-color: {t.accent_text};
}}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: {t.muted}; }}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{ border-color: {t.accent}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{
    background: {t.sunken}; color: {t.border_strong}; border-color: {t.border};
}}
QLineEdit[readOnly="true"] {{ background: {t.sunken}; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ border: none; width: 26px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url({i["down"]}); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url({i["down_off"]}); }}
QComboBox QAbstractItemView {{
    background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 5px; padding: 4px;
    outline: none; selection-background-color: {t.accent_soft}; selection-color: {t.text};
}}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 0 8px; border-radius: 5px; }}
QAbstractSpinBox {{ padding-right: 22px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    subcontrol-origin: border; width: 20px; border: none; background: transparent;
}}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; margin-top: 2px; margin-right: 2px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; margin-bottom: 2px; margin-right: 2px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t.sunken}; border-radius: 4px; }}
QAbstractSpinBox::up-arrow {{ image: url({i["up"]}); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url({i["down"]}); width: 10px; height: 10px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image: url({i["up_off"]}); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{ image: url({i["down_off"]}); }}

QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px; height: 16px; border: 1.5px solid {t.border_strong}; background: {t.surface};
}}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url({i["check"]}); }}
QRadioButton::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url({i["dot"]}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ background: {t.sunken}; border-color: {t.border}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {t.border_strong}; }}

QListWidget {{
    background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 5px; padding: 4px; outline: none;
}}
QListWidget::item {{ padding: 4px 6px; border-radius: 5px; }}
QListWidget::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
QListWidget:disabled {{ background: {t.sunken}; color: {t.border_strong}; border-color: {t.border}; }}

QProgressBar {{ background: {t.border}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}

QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 16px; height: 16px; margin: -7px 0; border-radius: 9px; background: {t.surface};
    border: 2px solid {t.accent};
}}

/* ---- the side with the result ---- */
#results {{ background: {t.window}; }}
#resultsTitle {{ font-family: {SERIF}; font-size: 17pt; font-weight: 700; }}
QTabBar QToolButton {{ background: {t.window}; border: 1px solid {t.border}; border-radius: 6px; padding: 2px; }}
QTabWidget::pane {{ border: 1px solid {t.border}; border-radius: 6px; background: {t.surface}; top: -1px; }}
QTabWidget::tab-bar {{ left: 4px; }}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {t.muted}; padding: 8px 14px; margin-right: 2px;
    border: none; border-bottom: 2px solid transparent; font-weight: 500;
}}
QTabBar::tab:hover {{ color: {t.text}; }}
QTabBar::tab:selected {{ color: {t.text}; border-bottom: 3px solid {t.mark}; font-weight: 600; }}
QPlainTextEdit, QTextEdit {{
    background: {t.surface}; border: none; border-radius: 6px; padding: 14px 18px;
    selection-background-color: {t.accent}; selection-color: {t.accent_text};
}}
#pictures {{ background: {t.surface}; }}
#pictureCaption {{ font-weight: 600; font-size: 11pt; padding-top: 8px; }}
#emptyState {{ background: {t.surface}; border: 1.5px dashed {t.border_strong}; border-radius: 6px; }}
#emptyTitle {{ font-family: {SERIF}; font-size: 19pt; font-weight: 700; }}
#emptyStep {{ background: {t.sunken}; border: 1px solid {t.border}; border-radius: 6px; }}
#emptyStepNumber {{ color: {t.accent}; font-family: {SERIF}; font-weight: 700; font-size: 14pt; }}
#panelIntro {{ color: {t.muted}; padding: 2px 2px 6px 2px; }}
#panelInfo {{ color: {t.text}; background: {t.sunken}; border: 1px solid {t.border}; border-radius: 5px; padding: 8px 10px; }}
#toolbar {{ background: {t.sunken}; border: 1px solid {t.border}; border-radius: 6px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea#chartScroll {{ background: {t.sunken}; border: 1px solid {t.border}; border-radius: 6px; }}

/* segmented choices: buttons that sit together as one control */
QRadioButton[segment="true"] {{
    background: {t.surface}; border: 1px solid {t.border_strong}; padding: 6px 12px; spacing: 0;
}}
QRadioButton[segment="true"]::indicator {{ width: 0; height: 0; border: none; background: transparent; image: none; }}
QRadioButton[segment="true"]:hover {{ background: {t.sunken}; }}
QRadioButton[segment="true"]:checked {{ background: {t.accent_soft}; border-color: {t.accent}; color: {t.text}; font-weight: 600; }}
QRadioButton[segment="true"]:disabled {{ color: {t.border_strong}; border-color: {t.border}; }}
QPushButton[segment="true"], QToolButton[segment="true"], QRadioButton[segment="true"] {{ border-radius: 0; }}
QPushButton[segment="true"], QToolButton[segment="true"] {{ padding: 6px 12px; }}
QPushButton[segment="true"][pos="first"], QToolButton[segment="true"][pos="first"], QRadioButton[segment="true"][pos="first"] {{
    border-top-left-radius: 5px; border-bottom-left-radius: 5px; }}
QPushButton[segment="true"][pos="last"], QToolButton[segment="true"][pos="last"], QRadioButton[segment="true"][pos="last"] {{
    border-top-right-radius: 5px; border-bottom-right-radius: 5px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {t.border_strong}; border-radius: 3px; min-height: 30px; min-width: 30px; }}
QScrollBar::handle:hover {{ background: {t.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QMenu {{ background: {t.surface}; border: 1px solid {t.border_strong}; border-radius: 5px; padding: 4px; }}
QMenu::item {{ padding: 6px 16px; border-radius: 5px; }}
QMenu::item:selected {{ background: {t.accent_soft}; }}
"""


def apply(app=None, dark: bool | None = None) -> Theme:
    """Style the whole app. ``dark``: None follows the computer's setting."""
    global current
    from PySide6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None:
        return current
    t = DARK if (is_dark() if dark is None else dark) else LIGHT
    if app.property("crochetTheme") == t.dark and current is t:
        return t
    current = t
    app.setStyle("Fusion")
    app.setPalette(palette(t))
    if not app.property("crochetFontSet"):
        app.setFont(ui_font())
        app.setProperty("crochetFontSet", True)
    app.setStyleSheet(stylesheet(t))
    app.setProperty("crochetTheme", t.dark)
    return t


def follow_system(app=None, on_change=None) -> None:
    """Switch between light and dark when the computer does."""
    from PySide6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None or app.property("crochetFollows"):
        return
    app.setProperty("crochetFollows", True)
    try:
        hints = app.styleHints()

        def changed(*_):
            apply(app)
            if on_change is not None:
                on_change()

        hints.colorSchemeChanged.connect(changed)
    except AttributeError:
        pass


def repolish(w) -> None:
    """After a dynamic property changed (``primary``, ``pos``...), redraw the widget with it."""
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()
