"""Rebuild the guide's diagrams: TikZ (.tex) -> PDF (pdflatex) -> PNG at 250 dpi (pdftoppm).

Needs a LaTeX install with TikZ and the libertine / newtx packages.
Run from anywhere: python scripts/diagrams/build.py
"""

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["cv", "ensemble", "swarm", "rules", "pipeline", "readme_pipeline", "readme_cv"]

env = dict(os.environ)
# MiKTeX fails on PATH entries that point at files instead of folders.
env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if not os.path.isfile(p))

for name in NAMES:
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                   cwd=HERE, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "250", "-png", "-singlefile", f"{name}.pdf", name],
                   cwd=HERE, env=env, check=True)
    print("built", name)

for ext in ("aux", "log"):
    for f in HERE.glob(f"*.{ext}"):
        f.unlink()
