"""Radiation from a +y dielectric horn over 80–120 GHz."""
from pathlib import Path

import numpy as np

from DGTD_2D_Ez import DGTD_2D_Ez

f_min = 80e9
f_max = 120e9
mm = 1e-3
dt = 0.5e-12  # Monitor sample interval. LTS sets each element's internal step.
sim = DGTD_2D_Ez(x_range=14*mm, y_range=14*mm, Nx=140, Ny=140,
                 f_min=f_min, f_max=f_max, Nt=480, dt=dt, backend="cpu")
sim.add_material("dielectric", epsilon_r=4)

# The 2 mm feed opens to a 5 mm aperture over a 3 mm linear flare.
horn = mm * np.array([(6, 6), (8, 6), (8, 7), (9.5, 10), (4.5, 10), (6, 7)])
sim.add_polygon(material="dielectric", vertices=horn)

sim.add_PML(pml_width=20, direction="xy")
sim.mesh("Extremely Coarse")

sim.add_source("waveguide-y", x=(2*mm, 12*mm), y=6.1*mm, amplitude=2, mode_index=0,
               modes_to_show=3)
sim.add_line_monitor(x=(21, 119), y=119, index=10)
sim.add_line_monitor(x=(21, 119), y=21, index=20)
sim.add_line_monitor(y=(21, 119), x=21, index=30)
sim.add_line_monitor(y=(21, 119), x=119, index=40)
sim.plot_mesh()
sim.run(record_stride=6, is_include_history=True)
checkpoint = Path("output") / "DGTD_2D_Ez" / "far_field.pkl"
checkpoint.parent.mkdir(parents=True, exist_ok=True)
sim.save(checkpoint, include_histories=True)

animation = sim.show_animation(fps=30, dynamic_clim=False, clim_smooth=0.25)
freqs = np.linspace(f_min, f_max, 3)
ff = sim.NF2FF(top=10, bottom=20, left=30, right=40, freqs=freqs, nphi=360, src_index=0)
power_spectrum = sim.power_spectrum(monitor_index=10, freqs=freqs, source_index=0)
sim.plot_power_spectrum(power_spectrum)
sim.show_FF(ff, freq_idx=np.arange(len(freqs)), component="Etheta")
