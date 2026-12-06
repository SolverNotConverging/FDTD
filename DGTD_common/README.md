# Discontinuous Galerkin time-domain Maxwell solvers

| Import | Propagation | Nodal fields |
|---|---|---|
| `from DGTD_1D import DGTD_1D` | Along z | Ey, Hx |
| `from DGTD_2D_Ez import DGTD_2D_Ez` | TMz in the xy plane | Ez, Hx, Hy |
| `from DGTD_2D_Hz import DGTD_2D_Hz` | TEz in the xy plane | Hz, Ex, Ey |

## Build and run

From the repository root, install the development requirements and build the native CPU extension. The CUDA backend uses CuPy and the NVIDIA runtime compiler. Install the CuPy wheel matching your CUDA installation, such as `cupy-cuda13x` for CUDA 13. On Windows with CUDA 13.3, make `%CUDA_PATH%\bin\x64` available on PATH so NVRTC can find its builtins.

```sh
python -m pip install -r requirements-dev.txt
python setup_cython.py build_ext --inplace
```

A TMz pulse crosses a dielectric slab. Changing the import and constructor to `DGTD_2D_Hz` runs the TEz case.

```python
from DGTD_2D_Ez import DGTD_2D_Ez

sim = DGTD_2D_Ez(x_range=.10, y_range=.06, Nx=40, Ny=24, f_max=5e9, Nt=600)
sim.config("cpu")  # or "cuda"
sim.add_PML(4)
sim.add_material("slab", epsilon_r=4, sigma_e=.01)
sim.add_rectangle(material="slab", x_position=(.048, .055), y_position=(.012, .048))
sim.add_source("line-soft", x=.025, y=(.018, .042), tw=6e-11)
sim.add_line_monitor(x=.075, y=(.018, .042), index=0)
sim.run(is_include_history=False, progress=False)

trace = sim.monitor_results[0]
power = sim.calculate_line_monitor_power_fft(0)
print(trace["Ez"].shape, power["freqs"].shape)
print(sim.local_dt.min(), sim.local_dt.max())
```

A graded interval mesh exercises three element sizes.

```python
import numpy as np
from DGTD_1D import DGTD_1D

z = np.r_[np.linspace(0, .02, 41), np.linspace(.02, .06, 41)[1:],
          np.linspace(.06, .10, 21)[1:]]
sim = DGTD_1D(.1, len(z)-1, f_max=5e9, Nt=600, nodes=z)
sim.set_boundary("absorbing", "absorbing")
sim.add_source(src_position=.015, tw=4e-11)
sim.add_point_monitor(.075)
sim.run(record_stride=10, progress=False)
print(sim.REF.shape, sim.TRN.shape, sim.Ey_history.shape)
```

## Runnable examples

Run the [1D Debye slab example](../DGTD_1D/examples/DGTD_1D_example.py) with `python -m DGTD_1D.examples.DGTD_1D_example`. It prints the local element time steps, plots probes on either side of the slab, and animates the pulse. Append `--backend cuda` to run it on the GPU.

Both planar packages use the same example names as their FDTD counterparts. Run them from the repository root, for example `python -m DGTD_2D_Ez.examples.Example_4_Farfield` or `python -m DGTD_2D_Hz.examples.Example_5_Broadband_Waveguide_Source`.

Each script displays the time-domain field animation. For a desktop Python environment that only has the Agg backend, install a windowing backend with `python -m pip install PyQt6`. The broadband comparison animates its broadband run. In the far-field examples, close the animation window to see the angular scattering pattern.

| Example | TMz | TEz |
|---|---|---|
| Excite a lossy disk and save snapshots | [Simple source](../DGTD_2D_Ez/examples/Example_1_Simple_Source.py) | [Simple source](../DGTD_2D_Hz/examples/Example_1_Simple_Source.py) |
| Sample total and scattered fields around a PEC cylinder | [TF/SF](../DGTD_2D_Ez/examples/Example_2_TFSF_Source.py) | [TF/SF](../DGTD_2D_Hz/examples/Example_2_TFSF_Source.py) |
| Launch a mode and compare upstream and downstream probes | [Waveguide](../DGTD_2D_Ez/examples/Example_3_Waveguide_Source.py) | [Waveguide](../DGTD_2D_Hz/examples/Example_3_Waveguide_Source.py) |
| Compute angular scattering patterns at 4 and 5 GHz | [Far field](../DGTD_2D_Ez/examples/Example_4_Farfield.py) | [Far field](../DGTD_2D_Hz/examples/Example_4_Farfield.py) |
| Compare single-frequency and broadband modal excitation | [Broadband port](../DGTD_2D_Ez/examples/Example_5_Broadband_Waveguide_Source.py) | [Broadband port](../DGTD_2D_Hz/examples/Example_5_Broadband_Waveguide_Source.py) |
| Compare transmitted power at two planes | [Flux](../DGTD_2D_Ez/examples/Flux_Test_Ez.py) | [Flux](../DGTD_2D_Hz/examples/Flux_Test_Hz.py) |
| Run the disk example with CUDA and inspect the LTS levels | [GPU](../DGTD_2D_Ez/examples/example_gpu.py) | [GPU](../DGTD_2D_Hz/examples/example_gpu.py) |
| Replay the simple-source checkpoint | [Animation](../DGTD_2D_Ez/examples/Animation.py) | [Animation](../DGTD_2D_Hz/examples/Animation.py) |

Run `Example_1_Simple_Source` before `Animation` for the same polarization. Each simple-source run writes `output/<solver>/simple_source.pkl` under the current directory.

## Mesh, materials and sampling

Lengths are in metres, time is in seconds, and H is normalized by the free-space impedance as in the Cartesian solvers. Each component has shape `(element_count, local_node_count)`. Intervals have two local nodes and triangles have three. An interface vertex has a separate trace in each adjacent element. Set initial fields directly using `sim.mesh.nodes` for the coordinates.

In 2D, `Nx` and `Ny` prescribe subdivisions of the rectangular boundary. Gmsh fills the interior with linear triangles. Pass `mesh="device.msh"` to load a planar first-order Gmsh mesh or `mesh=(points, triangles)` for existing connectivity. Use a conforming mesh with matching vertex IDs along shared edges. Choose coordinates from zero to the supplied domain extents for the index-based helpers and rectangular PML. Set `sim.periodic = "x"`, `"y"` or `"xy"` to pair matching opposite boundary faces. In 1D, `"x"` selects periodicity along the single propagation axis.

Materials support diagonal relative permittivity, permeability, electric and magnetic conductivity, and multiple Debye, Drude, and Lorentz electric poles. Use the same pole dictionaries or material objects as the FDTD solvers. Each element advances its polarization and current on its local clock. The trapezoidal constitutive solve couples all poles acting on the same electric component. Interval, rectangle, circle and triangle predicates select elements by centroid by default. Pass `subpixel=n` to average ordinary materials over equal-volume subelements and assign majority coverage for walls. For sharp dielectric or conducting surfaces, use a mesh whose faces follow those surfaces. PEC and PMC objects impose a wall flux at every exposed element face. Exterior boundaries support PEC, PMC and a zero-incoming-characteristic condition. The planar solvers also support convolutional PML with directional stretching and auxiliary memory.

1D sources excite a forward characteristic. A 2D point or line-soft source drives the scalar component. A line load integrates the local linear basis along the segment. Integer source and line-monitor coordinates refer to nominal grid indices, floating coordinates to metres. Point monitors take physical coordinates. Monitors interpolate the element polynomial at the requested location. On an interface the first containing element supplies the trace.

## Local time stepping and CUDA

`dt` is the interval between synchronized outputs. `Nt` counts those intervals. A supplied `dt` can exceed a fine element's CFL limit. The solver subdivides it locally by powers of two. Automatic selection also caps the output interval at one twentieth of the period at `f_max`. After a run, `lts_levels[k]` gives the number of halvings on element k and `local_dt[k]` its actual step in seconds. A uniform mesh/material can use a single tier.

Both native backends use a P1 local space-time predictor, a midpoint volume update, and an impedance-weighted upwind Maxwell flux. Each face uses the finer of its neighboring clocks. The solver evaluates both predicted traces at the same substep midpoint and accumulates the time-integrated correction until each neighbor advances. The P1 mass inverse and face mass matrix lift the corrections into the element.

The GPU keeps fields, predictors, face registers, source parameters, mesh data, and PML memory on the device throughout the run. Kernels and asynchronous transfers share one nonblocking stream. Snapshots and monitor samples go to preallocated pinned host arrays. One completion fence makes the results readable when `run` returns. Use `record_stride` or `is_include_history=False` to limit pinned host memory. The latter keeps monitors enabled. The CUDA progress bar counts submitted output steps.

The first recorded sample is at the end of the first output step. `sample_times`, `history_times` and each monitor's `time` array carry the timestamps. Subsequent calls to `run` continue from the current fields and time. `save(path)` and `load(path)` support restart at synchronized times. `show_animation()` displays the scalar field on its element mesh.

The shared FDTD interfaces cover point/line pulses, dispersive materials, walls, PML, histories, monitors and power spectra. Use `NF2FF(top=..., bottom=..., left=..., right=..., freqs=...)` with line monitors in vacuum to obtain the angular far-field pattern. For an oblique plane wave, use `add_source("sftf", x=(x0,x1), y=(y0,y1), angle=theta)`. The box encloses the total-field cells. Their exterior neighbors store scattered fields. The interface needs a homogeneous, lossless background, with scattering objects fully inside the box.

For a port propagating toward +x, use `add_source("waveguide-x", x=x0, y=(y0,y1), mode_index=0)`. Use `"waveguide-y"` for +y. The transverse finite-element eigenproblem uses the diagonal background material and conductor masks along the aperture. The solver projects paired electric and magnetic loads into the DG basis. For a broadband port, also pass `broadband=True` and `frequency_mode_pairs=[(f1, mode1), (f2, mode2), ...]`. Frequency anchors must cover a propagating mode and at least one Fourier bin for the chosen simulation duration. The aperture drives use collocated electric and magnetic samples. The first anchor's effective index is available as `source["n_eff"]` and all anchor indices as `source["broadband_n_effs"]`.

## Verification

```powershell
python -m unittest tests.dgtd.test_maxwell -v
$env:FDTD_TEST_REAL_CUDA = '1'
python -m unittest tests.dgtd.test_maxwell -v
```

The tests cover graded-mesh conservation and convergence, dielectric Fresnel coefficients, both 2D cavity polarizations, PML reflection, analytical dispersive relaxation, Gmsh import, checkpoint continuation, TF/SF leakage, port propagation direction and cutoff, far-field directionality, and hardware CPU/CUDA agreement.
