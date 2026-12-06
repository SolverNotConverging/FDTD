"""Replay the checkpoint written by Example_1_Simple_Source."""
from DGTD_2D_Hz import DGTD_2D_Hz
from DGTD_2D_Hz.examples.Example_1_Simple_Source import CHECKPOINT


def main():
    if not CHECKPOINT.is_file():
        raise SystemExit("Create the checkpoint with python -m DGTD_2D_Hz.examples.Example_1_Simple_Source")
    sim = DGTD_2D_Hz.load(CHECKPOINT)
    sim.show_animation(fps=30, dynamic_clim=True)


if __name__ == "__main__":
    main()
