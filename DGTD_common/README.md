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
sim.mesh()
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
sim.mesh()
sim.add_source(src_position=.015, tw=4e-11)
sim.add_point_monitor(.075)
sim.run(record_stride=10, progress=False)
print(sim.REF.shape, sim.TRN.shape, sim.Ey_history.shape)
```

## Runnable examples

Run the [1D Debye slab example](../DGTD_1D/examples/DGTD_1D_example.py) with `python -m DGTD_1D.examples.DGTD_1D_example`. It prints the local element time steps, plots probes on either side of the slab, and animates the pulse. Append `--backend cuda` to run it on the GPU.

Both planar packages use the same example names as their FDTD counterparts. Run them from the repository root, for example `python -m DGTD_2D_Ez.examples.Example_4_Farfield` or `python -m DGTD_2D_Hz.examples.Example_5_Broadband_Waveguide_Source`.

The planar demos use the FEM-style `"Extremely Coarse"` preset with P3 fields. They keep 80–120 animation frames and sample monitors every 0.5 ps. The far-field demos define each dielectric horn with one polygon. Gmsh fits the triangle edges to the 2 mm feed and the straight flare up to the 5 mm aperture. Use a finer mesh and longer observation time when comparing power or far-field spectra quantitatively.

Each script displays the time-domain field animation. For a desktop Python environment that only has the Agg backend, install a windowing backend with `python -m pip install PyQt6`. The broadband comparison animates its broadband run. In the far-field examples, close the animation window to see the angular scattering pattern.

| Example | TMz | TEz |
|---|---|---|
| Drive dielectric and conducting inclusions with point and line sources | [Simple source](../DGTD_2D_Ez/examples/Example_1_Simple_Source.py) | [Simple source](../DGTD_2D_Hz/examples/Example_1_Simple_Source.py) |
| Compute scattering from a PEC cylinder under oblique plane-wave illumination | [TF/SF](../DGTD_2D_Ez/examples/Example_2_TFSF_Source.py) | [TF/SF](../DGTD_2D_Hz/examples/Example_2_TFSF_Source.py) |
| Drive two crossing dielectric guides through perpendicular modal ports | [Waveguide](../DGTD_2D_Ez/examples/Example_3_Waveguide_Source.py) | [Waveguide](../DGTD_2D_Hz/examples/Example_3_Waveguide_Source.py) |
| Compute radiated power and far-field patterns for conformal dielectric horns | [80–120 GHz, +y port](../DGTD_2D_Ez/examples/Example_4_Farfield.py) | [30–50 GHz, +x port and PEC reflector](../DGTD_2D_Hz/examples/Example_4_Farfield.py) |
| Compare single-frequency and broadband modal excitation | [Broadband port](../DGTD_2D_Ez/examples/Example_5_Broadband_Waveguide_Source.py) | [Broadband port](../DGTD_2D_Hz/examples/Example_5_Broadband_Waveguide_Source.py) |
| Compare transmitted power at two planes | [Flux](../DGTD_2D_Ez/examples/Flux_Test_Ez.py) | [Flux](../DGTD_2D_Hz/examples/Flux_Test_Hz.py) |
| Excite a dielectric rectangle and disk on CUDA and inspect local time steps | [GPU](../DGTD_2D_Ez/examples/example_gpu.py) | [GPU](../DGTD_2D_Hz/examples/example_gpu.py) |
| Replay the simple-source checkpoint | [Animation](../DGTD_2D_Ez/examples/Animation.py) | [Animation](../DGTD_2D_Hz/examples/Animation.py) |

Run `Example_1_Simple_Source` before `Animation` for the same polarization. Each simple-source run writes `output/<solver>/simple_source.pkl` under the current directory.

## Mesh, materials and sampling

Lengths are in metres, time is in seconds, and H is normalized by the free-space impedance as in the Cartesian solvers. Each component has shape `(element_count, local_node_count)`. All three solvers default to cubic (P3) fields with four nodes per interval or ten per triangle. Set `element_order=4` in the constructor or in `sim.mesh(...)` for quartic (P4) fields with five or fifteen nodes. P1 and P2 are also supported. An interface vertex has a separate trace in each adjacent element. Set initial fields directly using `sim.mesh.nodes` for the coordinates.

On a generated mesh, the default number of intervals or boundary subdivisions along an axis is the nominal grid count divided by the field order, rounded up. For example, a nominal count of 60 gives 20 intervals at P3 or 15 at P4 before fitting material boundaries. Gmsh fills the 2D interior with straight-sided triangles. Pass `mesh="device.msh"` to load a planar first-order Gmsh mesh or `mesh=(points, triangles)` for existing connectivity. Use a conforming mesh with matching vertex IDs along shared edges. Choose coordinates from zero to the supplied domain extents for the index-based helpers and rectangular PML. Set `sim.periodic = "x"`, `"y"` or `"xy"` to pair matching opposite boundary faces. In 1D, `"x"` selects periodicity along the single propagation axis.

Define materials and geometry first. Each shape call stores a primitive. Then call `sim.mesh()` to build all regions together, or supply a resolution, target element size in metres, elements per free-space wavelength at `f_max`, or FEM-style preset such as `sim.mesh("Fine")`. Later geometry edits mark the mesh for rebuilding. Repeated calls reuse the completed mesh. Reading a field or mesh coordinates, plotting, saving, or running also builds a pending mesh. An explicit `resolution`, `max_element_size` or `wavelength_elements` sets the geometric mesh size directly. In 1D, `sim.mesh(nodes=z)` accepts graded intervals and includes material endpoints. In 2D, the constructor's nominal grid defines integer source coordinates and PML widths.

```python
sim.add_circle(material="PEC", center=(0.060, 0.060), radius=0.010)
mesh = sim.mesh(resolution=(36, 36), geometry_tolerance=1e-5)
fig, ax = sim.plot_mesh(color_by="lts", unit="mm", show=False)
fig.savefig("cylinder-mesh.png")
```

Mesh settings can also be passed as a dictionary, either positionally or with `config=`. The dictionary accepts the same options as the keyword interface. For the circular scattering demo, the following fits the conductor to within 25 µm while coarsening the surrounding triangles.

```python
mesh_config = {"preset": "Extremely Coarse", "element_order": 3, "geometry_tolerance": 25e-6}
sim.mesh(mesh_config)
```

All three solvers provide `sim.plot_mesh()`. By default it displays the elements colored by material. Pass `color_by="lts"` to preview the local steps before running, or `color_by=None` for plain connectivity. Conductor holes are outlined by boundary type. Supply a Matplotlib axis with `ax=` to combine plots or zoom into part of the mesh.

For generated 2D meshes, Gmsh partitions the domain along circle, rectangle, triangle and polygon boundaries. Use `sim.add_polygon(material=..., vertices=...)` for an ordered straight-sided outline, including a concave footprint. Both sides of a dielectric interface share vertices. PEC, PMC and surface-impedance objects leave holes, with a boundary flux on each exposed face. Later objects own overlapping regions. Each boundary edge on a circle is a chord whose endpoints lie on the circle. `geometry_tolerance` limits its maximum inward deviation in metres. Mesh refinement automatically uses the local time stepping described below. For a resistive surface, pass `material="SIBC", surface_impedance=120.0` to a shape method. The impedance is real, positive, frequency independent, and expressed in ohms.

Supplied meshes retain their connectivity. Supply fitted edges around conductors, either with the interior already removed or with interior cells for the solver to excise. For supplied meshes, ordinary materials are sampled by centroid or averaged over subelements with `subpixel=n`. The 1D interval material helper also supports subelement averaging. Materials support diagonal permittivity, permeability, electric and magnetic conductivity, and Debye, Drude and Lorentz poles. Each element advances its polarization and current on its local clock. Exterior boundaries support PEC, PMC and a zero-incoming-characteristic condition. The planar solvers also support convolutional PML.

1D sources excite a forward characteristic. A 2D point or line-soft source drives the scalar component. A line load integrates the local DG basis along the segment. Integer source and line-monitor coordinates refer to nominal grid indices, floating coordinates to metres. Point monitors take physical coordinates. Monitors interpolate the element polynomial at the requested location. On an interface the first containing element supplies the trace.

## Local time stepping and CUDA

`dt` is the interval between synchronized outputs. `Nt` counts those intervals. A supplied `dt` can exceed a fine element's CFL limit. The solver subdivides it locally by powers of two. Automatic selection also caps the output interval at one twentieth of the period at `f_max`. After a run, `lts_levels[k]` gives the number of halvings on element k and `local_dt[k]` its actual step in seconds. A uniform mesh/material can use a single tier.

Both native backends use the selected spatial order, a time-linear local predictor, a midpoint volume update, and an impedance-weighted upwind Maxwell flux. The CFL limit includes the element order. Each face uses the finer of its neighboring clocks. The solver evaluates both predicted traces at the same substep midpoint and accumulates the time-integrated correction until each neighbor advances. The element mass inverse and face mass matrix at the selected order lift the corrections into the element.

Both backends share one set of reference differentiation and lift matrices across the mesh. The Cython backend selects compiled kernels for the element order and advances each local subcycle outside the Python interpreter. Large tiers use OpenMP. Set `OMP_NUM_THREADS` before starting Python to limit the worker count. Windows and Linux builds enable OpenMP by default. Set `DGTD_OPENMP=0` for a serial build, or `DGTD_OPENMP=1` to opt in on macOS with an OpenMP-capable compiler. Use `build_ext --inplace --force` when changing the build setting.

The GPU keeps fields, predictors, face registers, source parameters, mesh data, and PML memory on the device throughout the run. Groups of CUDA threads share an element's predicted state and update its nodes in parallel. Repeated steps can replay a CUDA graph on one nonblocking stream. Snapshots go directly to pinned host arrays. Graph replay batches monitor samples in a bounded device buffer, including the final partial batch. One completion fence makes the results readable when `run` returns. Use `record_stride` or `is_include_history=False` to limit pinned host memory. The latter keeps monitors enabled. The CUDA progress bar counts submitted output steps.

The first recorded sample is at the end of the first output step. `sample_times`, `history_times` and each monitor's `time` array carry the timestamps. Subsequent calls to `run` continue from the current fields and time. `save(path)` and `load(path)` support restart at synchronized times. `show_animation()` displays the scalar field on its element mesh.

The shared FDTD interfaces cover point/line pulses, dispersive materials, walls, PML, histories, monitors and power spectra. Use `NF2FF(top=..., bottom=..., left=..., right=..., freqs=...)` with line monitors in vacuum to obtain the angular far-field pattern. For an oblique plane wave, use `add_source("sftf", x=(x0,x1), y=(y0,y1), angle=theta)`. The box encloses the total-field cells. Their exterior neighbors store scattered fields. The interface needs a homogeneous, lossless background, with scattering objects fully inside the box.

For a port propagating toward +x, use `add_source("waveguide-x", x=x0, y=(y0,y1), mode_index=0)`. Use `"waveguide-y"` for +y. The port solves a one-dimensional nodal FEM eigenproblem along its aperture. The port inherits the final DGTD field order, including changes made by `mesh(element_order=...)` after source definition. Each continuous FEM element spans approximately that many nominal intervals, with boundaries at material and wall transitions. Set `port_order` on the source to choose an independent degree from 1 to 4. The eigenvalue gives the squared propagation constant and the eigenvector gives the transverse field profile. FEM assembly and DG face integration use the same reference interval mass matrix. Port injection uses Gauss–Legendre quadrature on each aperture segment, with one more point than the larger of the FEM and DG orders. This integrates the product of the mode and DG test polynomial exactly on each segment. Triangle volume integration uses a mapped quadrature rule on the reference triangle. After running, `source["port_element_edges"]` gives the FEM boundaries as distances from the start of the aperture. For a broadband port, also pass `broadband=True` and `frequency_mode_pairs=[(f1, mode1), (f2, mode2), ...]`. Frequency anchors must cover a propagating mode and at least one Fourier bin for the chosen simulation duration. The aperture drives use collocated electric and magnetic samples. The first anchor's effective index is available as `source["n_eff"]` and all anchor indices as `source["broadband_n_effs"]`.

## Verification

```powershell
python -m unittest tests.dgtd.test_maxwell -v
$env:FDTD_TEST_REAL_CUDA = '1'
python -m unittest tests.dgtd.test_maxwell -v
```

The tests cover graded-mesh conservation and convergence, dielectric Fresnel coefficients, both 2D cavity polarizations, PML reflection, analytical dispersive relaxation, Gmsh import, checkpoint continuation, TF/SF leakage, port propagation direction and cutoff, far-field directionality, and hardware CPU/CUDA agreement.

To benchmark both backends on fixed interval and triangle meshes, run the following from the repository root. The benchmark reports median wall time for five complete `run()` calls after a warm-up for each case. It includes operator assembly, transfers and monitor sampling. Mesh construction and field histories are excluded.

```sh
python -m tests.dgtd.benchmark --backend both --large
```
