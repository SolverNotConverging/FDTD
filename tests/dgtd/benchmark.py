"""Time complete DGTD runs on fixed meshes. Run as python -m tests.dgtd.benchmark."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np

from DGTD_1D import DGTD_1D
from DGTD_2D_Ez import DGTD_2D_Ez


def interval(backend):
    z = np.r_[np.linspace(0, .04, 129), np.linspace(.04, .10, 65)[1:]]
    sim = DGTD_1D(.1, len(z)-1, 4e9, 160, nodes=z, backend=backend, element_order=3)
    sim.mesh()
    sim.add_source(.025, t0=0.)
    sim.add_point_monitor(.075)
    return sim


def triangles(backend, order, side, steps, pml=False):
    axis = np.linspace(0, .1, side+1)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel()))
    i = (np.arange(side)[:, None]*(side+1) + np.arange(side)).ravel()
    cells = np.vstack((np.column_stack((i, i+1, i+side+2)),
                       np.column_stack((i, i+side+2, i+side+1))))
    sim = DGTD_2D_Ez(.1, .1, side, side, 4e9, steps, mesh=(points, cells),
                     element_order=order, backend=backend)
    if pml:
        sim.add_PML(3)
    sim.mesh()
    sim.add_source("line-soft", .025, (.03, .06), t0=0.)
    sim.add_point_monitor(.075, .055)
    return sim


def benchmark(backend, repeat, large=False):
    cases = [("graded interval P3", interval, ()),
             ("triangle P1", triangles, (1, 24, 60)),
             ("triangle P3", triangles, (3, 40, 40)),
             ("triangle P4 PML", triangles, (4, 32, 30, True))]
    if large:
        cases.append(("large triangle P3", triangles, (3, 128, 40)))
    for label, make, args in cases:
        elapsed = []
        for _ in range(repeat+1):
            sim = make(backend, *args)
            start = perf_counter()
            sim.run(is_include_history=False, progress=False)
            elapsed.append(perf_counter()-start)
        print(f"{backend:4}  {label:19}  {len(sim.mesh.cells):6} elements  "
              f"{sim.Nt:3} steps  {1000*median(elapsed[1:]):9.3f} ms", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "both"), default="cpu")
    parser.add_argument("--repeat", type=int, default=5, help="timed runs after one warm-up")
    parser.add_argument("--large", action="store_true", help="also time 32,768 P3 triangles")
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("--repeat must be positive")
    for backend in (("cpu", "cuda") if options.backend == "both" else (options.backend,)):
        benchmark(backend, options.repeat, options.large)
