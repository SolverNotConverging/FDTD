"""Send a pulse through a two-pole Debye slab on a graded interval mesh."""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from DGTD_1D import DGTD_1D


def main(backend="cpu"):
    # Fit the slab faces exactly and refine only the dielectric region.
    z = np.r_[np.linspace(0., .035, 36), np.linspace(.035, .065, 91)[1:],
              np.linspace(.065, .10, 36)[1:]]
    sim = DGTD_1D(z_range=.10, Nz=len(z)-1, nodes=z, f_max=8e9,
                  Nt=500, dt=2e-12, backend=backend)
    sim.add_material("slab", epsilon_r=2.2, sigma_e=.01, debye=[
        {"delta_epsilon": 1.0, "tau": 12e-12},
        {"delta_epsilon": .3, "tau": 40e-12},
    ])
    sim.add_object(material="slab", region=(.035, .065))
    sim.set_boundary("absorbing", "absorbing")
    sim.add_source(src_position=.012, t0=160e-12, tw=40e-12)
    sim.add_point_monitor(.025)
    sim.add_point_monitor(.080)
    sim.run(record_stride=10)

    print("Element time steps (ps):", np.unique(sim.local_dt)*1e12)
    fig, ax = plt.subplots()
    for record, label in zip(sim.monitor_results, ("Before slab", "After slab")):
        ax.plot(record["time"]*1e9, record["Ey"][:, 0], label=label)
    ax.set(xlabel="Time (ns)", ylabel="Ey (V/m)")
    ax.legend()
    fig.tight_layout()
    plt.show()
    sim.show_animation(fps=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    main(parser.parse_args().backend)
