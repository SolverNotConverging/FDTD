"""Compare spectral power through two transverse planes of the same guide."""
import matplotlib.pyplot as plt

from DGTD_2D_Ez import DGTD_2D_Ez

sim = DGTD_2D_Ez(x_range=.16, y_range=.06, Nx=48, Ny=18,
                 f_max=8e9, Nt=480, dt=3e-12)
sim.set_boundary(left="absorbing", right="absorbing", bottom="PEC", top="PEC")
sim.add_PML(4, direction="x")
sim.add_source("waveguide-x", x=.045, y=(0., .06), mode_index=0,
               f_min=4e9, f_max=7e9, t0=280e-12, tw=80e-12)
planes = [sim.add_line_monitor(x=x, y=(0., .06)) for x in (.075, .110)]

sim.run(record_stride=10)

fig, ax = plt.subplots()
for plane, label in zip(planes, ("x = 75 mm", "x = 110 mm")):
    flux = sim.calculate_line_monitor_power_fft(plane)
    ax.plot(flux["freqs"]/1e9, flux["power"], label=label)
ax.set(xlim=(2., 9.), xlabel="Frequency (GHz)", ylabel="Forward power per FFT bin")
ax.legend()
fig.tight_layout()
animation = sim.show_animation(fps=30)
