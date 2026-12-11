"""What the bundled app runs (PyInstaller needs a script, not a module)."""
import sys

from crochetgen.app.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
