"""Start the app: ``crochetgen-app`` or ``python -m crochetgen.app``.

``--selftest FOLDER`` makes a small flat and a small amigurumi pattern without showing the
window, then exits (0 = it all worked). The installer builds run it to check the bundled app.
"""
import multiprocessing
import sys


def selftest(folder: str) -> int:
    import os
    import tempfile
    from pathlib import Path

    import numpy as np
    import trimesh
    from PIL import Image

    from . import jobs

    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    if getattr(sys, "frozen", False) and sys.platform == "win32":  # no console: write a log file instead
        sys.stdout = sys.stderr = open(out / "selftest.log", "w", encoding="utf-8", buffering=1)
    tmp = Path(tempfile.mkdtemp(prefix="crochet-selftest-"))
    pic = np.zeros((40, 60, 3), np.uint8)
    pic[:, :30] = (200, 40, 40)
    pic[10:30, 35:55] = (40, 40, 200)
    Image.fromarray(pic).save(tmp / "flag.png")
    r2 = jobs.run_2d(jobs.Settings2D(picture=str(tmp / "flag.png"), width_cm=30, colors=3), out / "flat")
    m = trimesh.creation.icosphere(subdivisions=3)
    m.vertices[:, 2] *= 1.3
    m.export(tmp / "egg.ply")
    # two helper processes, to check the bundled app can start its workers
    r3 = jobs.run_3d(jobs.Settings3D(model=str(tmp / "egg.ply"), height_cm=6, effort="quick"), out / "ami",
                     print, jobs=2)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from .window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(QSettings(str(tmp / "selftest.ini"), QSettings.Format.IniFormat))
    w.show_outcome(r2)
    k = w.paint_panel.add_color((240, 200, 40), "Yellow")
    w.paint_panel.painter.paint([(0, c) for c in range(5)], k)
    w.paint_panel._after_change()
    w.write_painted()
    painted = "Yellow" in (out / "flat" / "pattern.txt").read_text(encoding="utf-8")
    w.kind_3d.click()
    w.show_outcome(r3)
    w.grab().save(str(out / "window.png"))
    w.kind_flat.click()
    returned = w.tabs.currentWidget() is w.paint_panel and "Yellow" in w.outcome.pattern_text
    w._export_workspace().pattern.choose("words")  # the other styles need the bundled font and page
    followed = all((r.folder / "follow-along.html").exists() and w._files_ready(s) and s.outcome.style == "words"
                   for r, s in ((r2, w.flat), (r3, w.toy)))
    w.close()
    ok = painted and returned and followed and all(r.pdf and r.pdf.exists() for r in (r2, r3)) and (out / "window.png").exists()
    print("selftest", "passed" if ok else "FAILED", "->", out)
    del app
    return 0 if ok else 1


def main() -> int:
    multiprocessing.freeze_support()  # the installed app starts its helper processes through itself
    import os

    for name in ("stdout", "stderr"):  # a windowed app has no console; printing must not crash it
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2])
    from PySide6.QtWidgets import QApplication

    from .window import APP_NAME, MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
