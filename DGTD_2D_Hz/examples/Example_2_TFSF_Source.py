"""Illuminate a PEC cylinder with an oblique TF/SF plane wave."""
import matplotlib.pyplot as plt
import numpy as np

from DGTD_2D_Hz import DGTD_2D_Hz

sim = DGTD_2D_Hz(x_range=.12, y_range=.12, Nx=36, Ny=36,
                 f_max=6e9, Nt=520, dt=3e-12)
sim.add_PML(3)
sim.add_circle(material="PEC", center=(.060, .060), radius=.010)
sim.add_source("sftf", x=(.033, .087), y=(.033, .087), angle=np.deg2rad(30),
               f_min=3e9, f_max=6e9, t0=400e-12, tw=110e-12)
sim.add_point_monitor(.042, .060)
sim.add_point_monitor(.098, .060)

sim.run(record_stride=10)

fig, ax = plt.subplots()
for probe, label in zip(sim.monitor_results, ("Inside TF region", "Scattered field")):
    ax.plot(probe["time"]*1e9, probe["Hz"][:, 0], label=label)
ax.set(xlabel="Time (ns)", ylabel="Hz (normalized)")
ax.legend()
fig.tight_layout()
animation = sim.show_animation(fps=30)
