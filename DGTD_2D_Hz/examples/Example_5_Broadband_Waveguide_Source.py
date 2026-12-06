"""Compare center-frequency and broadband modal excitation in the same guide."""
import matplotlib.pyplot as plt
import numpy as np

from DGTD_2D_Hz.examples.Example_3_Waveguide_Source import build_guide


def main():
    frequencies = np.linspace(4e9, 7e9, 25)
    fig, ax = plt.subplots()
    for broadband, label in ((False, "Single modal solve"), (True, "Three modal anchors")):
        sim = build_guide()
        anchors = [(3.5e9, 1), (5.5e9, 1), (7.5e9, 1)] if broadband else None
        sim.add_source("waveguide-x", x=.045, y=(0., .06), mode_index=1,
                       f_min=4e9, f_max=7e9, t0=280e-12, tw=80e-12,
                       broadband=broadband, frequency_mode_pairs=anchors)
        plane = sim.add_line_monitor(x=.095, y=(0., .06))
        sim.run(is_include_history=False)
        spectrum = sim.power_spectrum(plane, frequencies, source_index=0)
        ax.plot(spectrum["freqs"]/1e9, spectrum["power"], label=label)

    ax.set(xlabel="Frequency (GHz)", ylabel="Source-normalized forward power")
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
