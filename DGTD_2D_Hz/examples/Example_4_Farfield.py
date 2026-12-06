"""Radiation from a +x dielectric horn with a PEC reflector over 30–50 GHz."""
from pathlib import Path

import numpy as np

from DGTD_2D_Hz import DGTD_2D_Hz

f_min = 30e9
f_max = 50e9
mm = 1e-3
dt = 0.5e-12  # Monitor sample interval. LTS sets each element's internal step.
sim = DGTD_2D_Hz(x_range=14*mm, y_range=14*mm, Nx=140, Ny=140,
                 f_min=f_min, f_max=f_max, Nt=720, dt=dt, backend="cpu")
sim.add_material("dielectric", epsilon_r=4)

# The 2 mm feed opens to a 5 mm aperture over a 3 mm linear flare.
horn = mm * np.array([(6, 6), (7, 6), (10, 4.5), (10, 9.5), (7, 8), (6, 8)])
sim.add_polygon(material="dielectric", vertices=horn)

sim.add_rectangle(material="PEC", x_position=(5.9*mm, 6*mm), y_position=(3*mm, 11*mm))

sim.add_PML(pml_width=20, direction="xy")
sim.mesh("Extremely Coarse")

sim.add_source("waveguide-x", y=(2*mm, 12*mm), x=6.5*mm, amplitude=2, mode_index=0,
               modes_to_show=3)
sim.add_line_monitor(x=(21, 119), y=119, index=10)
sim.add_line_monitor(x=(21, 119), y=21, index=20)
# The Hz reference uses the top, bottom and right monitors with the PEC reflector.
sim.add_line_monitor(y=(21, 119), x=119, index=40)

sim.run(record_stride=6, is_include_history=True)
checkpoint = Path("output") / "DGTD_2D_Hz" / "far_field.pkl"
checkpoint.parent.mkdir(parents=True, exist_ok=True)
sim.save(checkpoint, include_histories=True)

animation = sim.show_animation(fps=30, dynamic_clim=False, clim_smooth=0.25)
freqs = np.linspace(f_min, f_max, 10)
ff = sim.NF2FF(top=10, bottom=20, left=None, right=40, freqs=freqs, nphi=360, src_index=0)
power_spectrum = sim.power_spectrum(monitor_index=40, freqs=freqs, source_index=0)
sim.plot_power_spectrum(power_spectrum)
sim.show_FF(ff, freq_idx=np.arange(len(freqs)), component="Ephi")
