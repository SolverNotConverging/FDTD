"""Compare center-frequency and broadband modal excitation in the same guide."""
import matplotlib.pyplot as plt
import numpy as np

from DGTD_2D_Ez import DGTD_2D_Ez

frequencies = np.linspace(4e9, 7e9, 25)
fig, ax = plt.subplots()
for broadband, label in ((False, "Single modal solve"), (True, "Three modal anchors")):
    sim = DGTD_2D_Ez(x_range=.16, y_range=.06, Nx=48, Ny=18,
                     f_max=8e9, Nt=480, dt=3e-12)
    sim.set_boundary(left="absorbing", right="absorbing", bottom="PEC", top="PEC")
    sim.add_PML(4, direction="x")
    anchors = [(3.5e9, 0), (5.5e9, 0), (7.5e9, 0)] if broadband else None
    sim.add_source("waveguide-x", x=.045, y=(0., .06), mode_index=0,
                   f_min=4e9, f_max=7e9, t0=280e-12, tw=80e-12,
                   broadband=broadband, frequency_mode_pairs=anchors)
    plane = sim.add_line_monitor(x=.095, y=(0., .06))
    # Keep the broadband snapshots for the animation below.
    sim.run(record_stride=10, is_include_history=broadband)
    spectrum = sim.power_spectrum(plane, frequencies, source_index=0)
    ax.plot(spectrum["freqs"]/1e9, spectrum["power"], label=label)

ax.set(xlabel="Frequency (GHz)", ylabel="Source-normalized forward power")
ax.legend()
fig.tight_layout()
animation = sim.show_animation(fps=30)
