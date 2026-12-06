"""Calculate the PEC cylinder's angular scattering pattern from four monitors."""
import numpy as np

from DGTD_2D_Ez import DGTD_2D_Ez

sim = DGTD_2D_Ez(x_range=.12, y_range=.12, Nx=36, Ny=36,
                 f_max=6e9, Nt=520, dt=3e-12)
sim.add_PML(3)
sim.add_circle(material="PEC", center=(.060, .060), radius=.010)
sim.add_source("sftf", x=(.033, .087), y=(.033, .087), angle=np.deg2rad(30),
               f_min=3e9, f_max=6e9, t0=400e-12, tw=110e-12)

# The closed contour samples scattered fields in vacuum outside the TF/SF box.
span = (.020, .100)
top = sim.add_line_monitor(x=span, y=span[1])
bottom = sim.add_line_monitor(x=span, y=span[0])
left = sim.add_line_monitor(x=span[0], y=span)
right = sim.add_line_monitor(x=span[1], y=span)

sim.run(record_stride=10)
pattern = sim.NF2FF(top=top, bottom=bottom, left=left, right=right,
                    freqs=[4e9, 5e9], nphi=360, src_index=0)
animation = sim.show_animation(fps=30)
sim.show_FF(pattern, freq_idx=[0, 1], component="Etheta", db=True)
