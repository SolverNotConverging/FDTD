"""Compare spectral power through two transverse planes of the same guide."""
import matplotlib.pyplot as plt

from DGTD_2D_Hz.examples.Example_3_Waveguide_Source import build_guide


def main():
    sim = build_guide()
    sim.add_source("waveguide-x", x=.045, y=(0., .06), mode_index=1,
                   f_min=4e9, f_max=7e9, t0=280e-12, tw=80e-12)
    planes = [sim.add_line_monitor(x=x, y=(0., .06)) for x in (.075, .110)]
    sim.run(is_include_history=False)

    fig, ax = plt.subplots()
    for plane, label in zip(planes, ("x = 75 mm", "x = 110 mm")):
        flux = sim.calculate_line_monitor_power_fft(plane)
        ax.plot(flux["freqs"]/1e9, flux["power"], label=label)
    ax.set(xlim=(2., 9.), xlabel="Frequency (GHz)", ylabel="Forward power per FFT bin")
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
