"""Run the dielectric-disk example with the custom CUDA kernels and LTS."""
import numpy as np

from DGTD_2D_Ez.examples.Example_1_Simple_Source import build_simulation


def main():
    sim = build_simulation(backend="cuda")
    sim.run(record_stride=10)
    probe = sim.monitor_results[0]["Ez"][:, 0]
    print(f"Peak |Ez| at the probe: {np.max(np.abs(probe)):.6g}")
    print("Element time steps (ps):", np.unique(sim.local_dt)*1e12)
    sim.show_animation(fps=30)


if __name__ == "__main__":
    main()
