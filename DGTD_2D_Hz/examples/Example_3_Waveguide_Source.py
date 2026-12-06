"""Launch a TEz mode along a vacuum guide with PEC side walls."""
import matplotlib.pyplot as plt

from DGTD_2D_Hz import DGTD_2D_Hz


def build_guide():
    sim = DGTD_2D_Hz(x_range=.16, y_range=.06, Nx=48, Ny=18,
                     f_max=8e9, Nt=480, dt=3e-12)
    sim.set_boundary(left="absorbing", right="absorbing", bottom="PEC", top="PEC")
    sim.add_PML(4, direction="x")
    return sim


def main():
    sim = build_guide()
    sim.add_source("waveguide-x", x=.045, y=(0., .06), mode_index=1,
                   f_min=4e9, f_max=7e9, t0=280e-12, tw=80e-12)
    sim.add_point_monitor(.025, .015)
    sim.add_point_monitor(.085, .015)
    sim.run(is_include_history=False)
    print(f"Mode 1 effective index at 5.5 GHz: {sim.sources[0]['n_eff']:.5f}")

    fig, ax = plt.subplots()
    for probe, label in zip(sim.monitor_results, ("Upstream", "Downstream")):
        ax.plot(probe["time"]*1e9, probe["Hz"][:, 0], label=label)
    ax.set(xlabel="Time (ns)", ylabel="Hz (normalized)")
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
