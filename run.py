"""Запуск ноутбуков в порядке номеров из выбранного интерпретатора."""

import os
import sys
import nbformat

from pathlib import Path
from nbclient import NotebookClient

from src.data import ROOT, prepare

if __name__ == "__main__":
    os.chdir(ROOT)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )

    if not sys.argv[1:]:
        prepare()

    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if sys.argv[1:] and str(int(path.name[:2])) not in sys.argv[1:]:
            continue
        print(path.name, flush=True)

        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)

        NotebookClient(nb, timeout=1200, kernel_name="python3").execute(cwd=str(ROOT))
        nbformat.write(nb, path)
