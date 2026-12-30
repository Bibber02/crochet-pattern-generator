# PyInstaller recipe for the desktop app. Build with:  pyinstaller packaging/crochet.spec
# Gives dist/Crochet Pattern Maker/ (Windows, Linux) or dist/Crochet Pattern Maker.app (Mac).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

HERE = Path(SPECPATH)
NAME = "Crochet Pattern Maker"
VERSION = "0.21.0"

# Qt parts the app never uses: leaving them out makes the download much smaller
UNUSED = ["tkinter", "matplotlib", "skimage", "IPython", "pytest", "hypothesis",
          "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
          "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml", "PySide6.QtQuickWidgets",
          "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtCharts",
          "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
          "PySide6.QtBluetooth", "PySide6.QtNetworkAuth", "PySide6.QtSql", "PySide6.QtTest",
          "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtLocation", "PySide6.QtPositioning",
          "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech",
          "PySide6.QtWebSockets", "PySide6.QtWebChannel", "PySide6.QtRemoteObjects", "PySide6.QtScxml",
          "PySide6.QtStateMachine", "PySide6.QtSvg", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets"]

a = Analysis(
    [str(HERE / "app_entry.py")],
    pathex=[str(HERE.parent / "src")],
    datas=collect_data_files("trimesh") + [(str(HERE.parent / "src/crochetgen/data"), "crochetgen/data")],
    hiddenimports=collect_submodules("crochetgen", filter=lambda name: name != "crochetgen.mcp_server"),  # the app has no MCP
    excludes=UNUSED,
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = str(HERE / ("icon.icns" if sys.platform == "darwin" else "icon.ico"))
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME, console=False, icon=icon,
          upx=False, argv_emulation=False)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
if sys.platform == "darwin":
    app = BUNDLE(coll, name=f"{NAME}.app", icon=icon, bundle_identifier="io.github.bibber02.crochetgen",
                 version=VERSION,
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": VERSION,
                             "LSMinimumSystemVersion": "12.0"})
