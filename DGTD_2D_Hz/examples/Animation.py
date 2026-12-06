"""Replay the checkpoint written by Example_1_Simple_Source."""
from pathlib import Path

from DGTD_2D_Hz import DGTD_2D_Hz

CHECKPOINT = Path("output") / "DGTD_2D_Hz" / "simple_source.pkl"

if not CHECKPOINT.is_file():
    raise SystemExit("Create the checkpoint with python -m DGTD_2D_Hz.examples.Example_1_Simple_Source")
sim = DGTD_2D_Hz.load(CHECKPOINT)
animation = sim.show_animation(fps=30, dynamic_clim=False)
