"""Excite a lossy dielectric disk and save field snapshots for Animation.py."""
from pathlib import Path

import matplotlib.pyplot as plt

from DGTD_2D_Ez import DGTD_2D_Ez


CHECKPOINT = Path("output") / "DGTD_2D_Ez" / "simple_source.pkl"


def build_simulation(backend="cpu"):
    sim = DGTD_2D_Ez(x_range=.10, y_range=.06, Nx=30, Ny=18,
                     f_max=6e9, Nt=300, dt=3e-12, backend=backend)
    sim.add_PML(3)
    sim.add_material("disk", epsilon_r=3., sigma_e=.015)
    sim.add_circle(material="disk", center=(.052, .030), radius=.010)
    sim.add_source("point", x=.024, y=.030, t0=140e-12, tw=35e-12)
    sim.add_point_monitor(.078, .030)
    return sim


def main():
    sim = build_simulation()
    sim.run(record_stride=10)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    sim.save(CHECKPOINT)
    print(f"Saved {sim.Nt_rec} field snapshots to {CHECKPOINT}")

    probe = sim.monitor_results[0]
    fig, ax = plt.subplots()
    ax.plot(probe["time"]*1e9, probe["Ez"][:, 0])
    ax.set(xlabel="Time (ns)", ylabel="Ez (V/m)", title="Pulse beyond the disk")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
