"""Run the dielectric-disk example with the custom CUDA kernels and LTS."""
import numpy as np

from DGTD_2D_Hz import DGTD_2D_Hz

sim = DGTD_2D_Hz(x_range=.10, y_range=.06, Nx=30, Ny=18,
                 f_max=6e9, Nt=300, dt=3e-12, backend="cuda")
sim.add_PML(3)
sim.add_material("disk", epsilon_r=3., sigma_e=.015)
sim.add_circle(material="disk", center=(.052, .030), radius=.010)
sim.add_source("point", x=.024, y=.030, t0=140e-12, tw=35e-12)
sim.add_point_monitor(.078, .030)

sim.run(record_stride=10)
probe = sim.monitor_results[0]["Hz"][:, 0]
print(f"Peak |Hz| at the probe: {np.max(np.abs(probe)):.6g}")
print("Element time steps (ps):", np.unique(sim.local_dt)*1e12)
animation = sim.show_animation(fps=30)
