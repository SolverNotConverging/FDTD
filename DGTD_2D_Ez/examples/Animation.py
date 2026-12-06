"""Replay the checkpoint written by Example_1_Simple_Source."""
from pathlib import Path

from DGTD_2D_Ez import DGTD_2D_Ez

CHECKPOINT = Path("output") / "DGTD_2D_Ez" / "simple_source.pkl"

if not CHECKPOINT.is_file():
    raise SystemExit("Create the checkpoint with python -m DGTD_2D_Ez.examples.Example_1_Simple_Source")
sim = DGTD_2D_Ez.load(CHECKPOINT)
animation = sim.show_animation(fps=30, dynamic_clim=False)
