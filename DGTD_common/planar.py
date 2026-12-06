from os import PathLike
from copy import copy

import numpy as np

from .mesh import Mesh, rectangle
from .basis import interval_quadrature, polynomial_order
from .geometry import Region, cut_supplied_mesh, polygon_vertices, tag_faces, transfer_fields
from .solver import Solver, count, positive


class Planar(Solver):
    def __init__(self, x_range, y_range, Nx, Ny, f_max, Nt, f_min=None, dt=None, subpixel=1, *,
                 mesh=None, backend="cpu", element_order=3):
        self.x_range, self.y_range = positive(x_range, "x_range"), positive(y_range, "y_range")
        self.Nx, self.Ny = count(Nx, "Nx"), count(Ny, "Ny")
        self.dx, self.dy = self.x_range/self.Nx, self.y_range/self.Ny
        self.subpixel = count(subpixel, "subpixel")
        self.f_min = f_min
        self._initialize(f_max, Nt, dt, backend)
        self._supplied_mesh = mesh
        self._regions = []
        self.element_order = polynomial_order(element_order)
        self._resolution = None
        self._explicit_resolution = False
        self._geometry_tolerance = None
        self._pml_options = None

    def _configure_mesh(self, preset=None, *, resolution=None, max_element_size=None,
                        wavelength_elements=None, geometry_tolerance=None, element_order=None):
        order = self.element_order if element_order is None else polynomial_order(element_order)
        default = tuple((n+order-1)//order for n in (self.Nx, self.Ny))
        keep_size = self._explicit_resolution or order == self.element_order
        current = self._resolution if self._resolution and keep_size else default
        sizes = self._mesh_resolution(preset, resolution, max_element_size, wavelength_elements,
                                      order, (self.x_range, self.y_range), current)
        tolerance = (self._geometry_tolerance if geometry_tolerance is None else
                     positive(geometry_tolerance, "geometry_tolerance"))
        if self._supplied_mesh is not None and any(x is not None for x in
                (resolution, max_element_size, wavelength_elements, preset, tolerance)):
            raise ValueError("Global size controls require a generated mesh; mesh= supplies fixed connectivity")
        if (self._mesh_dirty or order != self.element_order or sizes != self._resolution
                or (self._regions and tolerance != self._geometry_tolerance)):
            self._remesh(self._regions, sizes, tolerance, order)
        if any(v is not None for v in (preset, resolution, max_element_size, wavelength_elements)):
            self._explicit_resolution = True
        self._geometry_tolerance = tolerance
        return self.mesh

    def _remesh(self, regions, sizes, tolerance, order):
        if self.time:
            raise ValueError("Configure conformal geometry before advancing the fields")
        base = self._supplied_mesh
        if base is None:
            shapes = [(r.kind, r.coords, r.wall) for r in regions]
            data = rectangle(self.x_range, self.y_range, *sizes, shapes=shapes, tolerance=tolerance)
            mesh = Mesh(*data[:2], dim=2)
            labels, edges = data[2:] if shapes else (None, [])
        else:
            if not isinstance(base, Mesh):
                data = (rectangle(self.x_range, self.y_range, *sizes, path=base)
                        if isinstance(base, (str, PathLike)) else base)
                base = Mesh(*data, dim=2)
            mesh, edges = cut_supplied_mesh(base, regions) if regions else (copy(base), [])
            labels = None
        tag_faces(mesh, edges, regions)
        mesh.set_order(order)
        # Prepare all cell-indexed state before publishing the replacement mesh.
        trial = copy(self)
        trial._allocate_mesh(mesh)
        trial.element_order = order
        trial._supplied_mesh = base
        trial._regions, trial._resolution, trial._geometry_tolerance = regions, sizes, tolerance
        for i, obj in enumerate(regions):
            if not obj.wall:
                if labels is None:
                    trial._fill(obj.inside, obj.subpixel, obj.material)
                else:
                    trial._assign(labels == i, obj.material)
        if self._pml_options is not None:
            trial.add_PML(*self._pml_options)
        if "mesh" in vars(self):
            previous = copy(self)
            previous._mesh_dirty = False
            transfer_fields(previous, trial)
        trial.sources = [s.copy() for s in self.sources]
        for source in trial.sources:
            start, end = source["bounds"]
            if source.get("_inherit_port_order"):
                source["port_order"] = order
            if source["kind"] == "point":
                cell, weights = mesh.locate(start)
                source["locations"] = [(cell, weights, min(self.dx, self.dy))]
            elif source["kind"] != "sftf":
                source["locations"] = trial._line_load(start, end, source["kind"].startswith("waveguide"))
        vars(self).update(vars(trial))

    def set_boundary(self, left="PEC", right="PEC", bottom="PEC", top="PEC"):
        self.boundaries = [self._wall_code(b) for b in (left, right, bottom, top)]

    def add_PML(self, pml_width, order=3, direction="xy", sigma_max=None,
                kappa_max=7, alpha_max=0.025, R0=1e-8):
        """Unsplit convolutional PML; integer width is in nominal grid cells."""
        if direction not in ("x", "y", "xy") or not 0 < R0 < 1:
            raise ValueError("Specify direction x, y or xy and 0 < R0 < 1")
        order = positive(order, "order")
        kappa_max = positive(kappa_max, "kappa_max")
        if not np.isfinite(alpha_max) or alpha_max < 0 or kappa_max < 1:
            raise ValueError("Require alpha_max >= 0 and kappa_max >= 1")
        width = positive(pml_width, "pml_width")
        options = (pml_width, order, direction, sigma_max, kappa_max, alpha_max, R0)
        if self._mesh_dirty:
            self._pml_options = options
            return
        n = len(self.mesh.cells)
        profile = np.zeros((n, 2, 3))
        profile[:, :, 0] = 1.
        for d, axis in enumerate("xy"):
            if axis not in direction:
                continue
            length = (self.x_range, self.y_range)[d]
            layer = width*(self.dx, self.dy)[d] if isinstance(pml_width, (int, np.integer)) else width
            if 2*layer >= length:
                raise ValueError("Opposing PML layers must leave an interior")
            sigma = (-(order+1)*np.log(R0)/(2*self.eta0*layer)
                     if sigma_max is None else positive(sigma_max, "sigma_max"))
            coord = self.mesh.centers[:, d]
            depth = np.maximum(0., 1.-np.minimum(coord, length-coord)/layer)
            power = depth**order
            inv = 1./(1.+(kappa_max-1)*power)
            rate = sigma*power/self.eps0
            alpha = np.where(depth > 0, alpha_max*(1-depth)**order/self.eps0, 0.)
            profile[:, d, 0] = inv
            profile[:, d, 1] = -rate*inv**2
            profile[:, d, 2] = rate*inv + alpha
        self.pml = profile
        self._pml_memory = np.zeros((*self.mesh.nodes.shape[:2], 2, 2))
        self._pml_options = options

    def _add_region(self, kind, coords, subpixel, ER, MR, material, sigma_e, sigma_m, surface_impedance):
        coords = np.asarray(coords, dtype=float)
        if not np.isfinite(coords).all():
            raise ValueError("Geometry coordinates must be finite")
        n = self.subpixel if subpixel is None else count(subpixel, "subpixel")
        impedance = 0.
        if isinstance(material, str) and material.upper() == "SIBC":
            if surface_impedance is None or any(v is not None for v in (ER, MR, sigma_e, sigma_m)):
                raise ValueError("SIBC requires a real positive surface_impedance in ohms")
            z = positive(surface_impedance, "surface_impedance") / self.eta0
            impedance = z if self.components[0][0] == "Ez" else 1/z
            wall, mat = 3, None
        else:
            if surface_impedance is not None:
                raise ValueError("surface_impedance applies to SIBC objects")
            mat = self._resolve(ER, MR, material, sigma_e, sigma_m)
            wall = 0 if mat.kind == "ordinary" else self._wall_code(mat.kind)
        region = Region(kind, coords.tolist(), mat, wall, impedance, n)
        if self.time:
            raise ValueError("Define geometry before advancing the fields")
        self._regions.append(region)
        self._mesh_dirty = True

    def add_rectangle(self, ER=None, MR=None, x_position=None, y_position=None,
                      subpixel=None, material=None, sigma_e=None, sigma_m=None, surface_impedance=None):
        lo = (min(x_position), min(y_position))
        hi = (max(x_position), max(y_position))
        if lo[0] == hi[0] or lo[1] == hi[1]:
            raise ValueError("A rectangle must have positive area")
        self._add_region("polygon", [lo, (hi[0], lo[1]), hi, (lo[0], hi[1])],
                         subpixel, ER, MR, material, sigma_e, sigma_m, surface_impedance)

    def add_circle(self, ER=None, MR=None, center=None, radius=None, nsub=None, subpixel=None,
                   material=None, sigma_e=None, sigma_m=None, surface_impedance=None):
        x, y = center
        self._add_region("circle", [x, y, positive(radius, "radius")],
                         nsub if subpixel is None else subpixel, ER, MR,
                         material, sigma_e, sigma_m, surface_impedance)

    def add_polygon(self, ER=None, MR=None, vertices=None, subpixel=None, material=None,
                    sigma_e=None, sigma_m=None, surface_impedance=None):
        """Add a straight-sided region using vertices in clockwise or counterclockwise order."""
        self._add_region("polygon", polygon_vertices(vertices), subpixel, ER, MR, material,
                         sigma_e, sigma_m, surface_impedance)

    def add_triangle(self, ER=None, MR=None, vertices=None, subpixel=None, material=None,
                     sigma_e=None, sigma_m=None, surface_impedance=None):
        a, b, c = np.asarray(vertices, dtype=float)
        if np.linalg.det([b-a, c-a]) == 0:
            raise ValueError("A triangle must have positive area")
        self._add_region("polygon", [a,b,c], subpixel, ER, MR, material, sigma_e, sigma_m,
                         surface_impedance)

    def _span(self, x, y):
        bounds = []
        for value, spacing in [(x, self.dx), (y, self.dy)]:
            data = np.atleast_1d(value)
            if len(data) not in (1, 2) or not np.isfinite(data).all():
                raise ValueError("Use a coordinate or a pair of endpoints")
            data = data*spacing if data.dtype.kind in "iu" else data
            bounds.append((data.min(), data.max()))
        start, end = np.asarray(bounds).T
        if np.count_nonzero(end-start) > 1:
            raise ValueError("Line must be horizontal or vertical")
        return start, end

    def _line_load(self, start, end, modal=False):
        # Split at triangle crossings to integrate each polynomial separately.
        mesh = self.mesh
        delta = end-start
        w0 = np.einsum("cnd,cd->cn", mesh.grad, start-mesh.nodes[:, 0])
        w0[:, 0] += 1
        dw = mesh.grad @ delta
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = -w0/dw
        lo = np.maximum(0, np.where(dw > 0, crossing, -np.inf).max(axis=1))
        hi = np.minimum(1, np.where(dw < 0, crossing, np.inf).min(axis=1))
        intersects = (hi > lo) & ~np.any((dw == 0) & (w0 < -1e-12), axis=1)
        panels = max(2 if modal else 1, int(np.ceil(max(delta/np.array([self.dx, self.dy])))))
        cuts = np.unique(np.r_[np.linspace(0., 1., panels+1), lo[intersects], hi[intersects]])
        length = np.linalg.norm(delta)
        xi, weights = interval_quadrature(mesh.basis.order)
        loads = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b-a > 1e-13:
                point = start+0.5*(a+b)*delta
                try:
                    cell, w = mesh.locate_barycentric(point)
                except ValueError:
                    obstacle = next((r for r in reversed(self._regions) if r.inside(point)), None)
                    if obstacle is None or not obstacle.wall:
                        raise
                    if not modal:
                        continue
                    if obstacle.wall == 3:
                        raise ValueError("Waveguide eigenmodes require a PEC or PMC aperture wall")
                    # Preserve physical aperture distances across excised conductor spans.
                    cell, w = -obstacle.wall, np.zeros(3)
                span = (b-a)*length
                if not modal:
                    bary = w + (xi[:,None]-.5)*span*(mesh.grad[cell] @ (delta/length))
                    w = weights @ mesh.basis.values(bary)
                loads.append((cell, w, span))
        return loads

    def add_source(self, kind, x, y, amplitude=1., t0=None, tw=None, f_min=None, f_max=None,
                   mode_index=0, modes_to_show=4, eig_guess=None, is_show=False, angle=None,
                   broadband=False, frequency_mode_pairs=None, port_order=None):
        from .excitations import waveform
        kind = kind.lower()
        modal = kind in ("waveguide-x", "waveguide-y")
        inherit_order = modal and port_order is None
        if modal:
            port_order = self.element_order if inherit_order else polynomial_order(port_order)
        if broadband and not modal or frequency_mode_pairs is not None and not broadband:
            raise ValueError("Frequency-mode pairs require a broadband waveguide port")
        if modal and (int(mode_index) != mode_index or mode_index < 0):
            raise ValueError("mode_index must be a non-negative integer")
        low = self.f_min if f_min is None else f_min
        high = self.f_max if f_max is None else positive(f_max, "source f_max")
        if tw is None:
            tw = (.5 if low is None else (.25 if low == high else 2.))/high
        if t0 is None:
            t0 = tw if low == high else 4*tw
        if kind == "sftf":
            px, qx = self._span(x, 0.)
            py, qy = self._span(0., y)
            start, end = px+py, qx+qy
            if not np.all(end > start) or angle is None or not np.isfinite(angle):
                raise ValueError("TF/SF needs a rectangular span and a finite propagation angle")
        else:
            start, end = self._span(x, y)
        if kind == "point" and np.array_equal(start, end):
            locations = [] if self._mesh_dirty else [(*self.mesh.locate(start), min(self.dx, self.dy))]
        elif kind == "sftf":
            locations = []
        elif (kind == "line-soft" or modal) and np.any(start != end):
            if modal and (end-start)[int(kind == "waveguide-y")] != 0:
                raise ValueError("Waveguide aperture must be perpendicular to the launch axis")
            locations = [] if self._mesh_dirty else self._line_load(start, end, modal)
        else:
            raise ValueError("Invalid source kind or aperture geometry")
        source = self._add_drive(locations, amplitude, t0, tw, low, high)
        aperture = self.dx*self.dy if kind == "point" else np.linalg.norm(end-start)
        source.update(kind=kind, aperture=2*(end-start).sum() if kind == "sftf" else aperture,
                      broadband=bool(broadband), mode_index=int(mode_index), eig_guess=eig_guess,
                      frequency_mode_pairs=frequency_mode_pairs, bounds=(start, end), angle=angle, port_order=port_order,
                      _inherit_port_order=inherit_order,
                      _preview_modes=bool(is_show and modal), modes_to_show=modes_to_show)
        if is_show:
            from matplotlib import pyplot as plt
            t = (np.linspace(0., t0+4*tw, 512) if self._mesh_dirty and self._requested_dt is None
                 else np.arange(self.Nt)*(self._requested_dt or self.dt))
            plt.plot(t, waveform(source, t))
            plt.xlabel("Time (s)")
            plt.ylabel("Source amplitude")
            plt.show()

    def add_line_monitor(self, x, y, t=None, index=None):
        start, end = self._span(x, y)
        delta = end-start
        if not delta.any():
            raise ValueError("Monitor needs a nonzero line segment")
        axis = int(np.argmax(delta))
        n = max(1, round(delta[axis]/(self.dx, self.dy)[axis]))
        points = start + (np.arange(n)[:, None]+0.5)*delta/n
        if t is not None and (len(t) != 2 or not np.isfinite(t).all()):
            raise ValueError("Monitor time window requires two finite endpoints")
        monitor = self._monitor(points, index, ("horizontal", "vertical")[axis], t)
        self.monitors[-1]["spacing"] = delta[axis]/n
        return monitor

    def NF2FF(self, top=None, bottom=None, left=None, right=None,
              freqs=None, nphi=361, src_index=None):
        """Equivalent-current radiation pattern on axis-aligned vacuum monitors."""
        sides = dict(top=top, bottom=bottom, left=left, right=right)
        records = {m["index"]: m for m in self.monitor_results}
        if all(i is None for i in sides.values()):
            raise ValueError("Specify at least one contour monitor")
        freq = np.atleast_1d(np.asarray(freqs, dtype=float))
        if freq.ndim != 1 or not freq.size or not np.all((freq >= 0) & (freq <= .5/self.dt)):
            raise ValueError("Supply frequencies between zero and Nyquist")
        phi = np.linspace(0, 2*np.pi, count(nphi, "nphi"), endpoint=False)
        directions = np.stack((np.cos(phi), np.sin(phi)))
        k = 2*np.pi*freq/self.c0
        pattern = np.zeros((len(freq), len(phi)), dtype=complex)
        tm = self.components[0][0] == "Ez"
        for side, index in sides.items():
            if index is None:
                continue
            mon = records[index]
            horizontal = side in ("bottom", "top")
            if mon["orientation"] != ("horizontal" if horizontal else "vertical"):
                raise ValueError(f"Monitor {index} has the wrong orientation for {side}")
            axis = int(horizontal)
            sign = 1 if side in ("top", "right") else -1
            scalar = mon[self.components[0][0]]
            # q=(-Hy,Hx) for TMz and q=(Ey,-Ex) for TEz.
            name, component_sign = self.components[1+axis]
            flux = component_sign*mon[name]
            time_dft = self.dt*np.exp(-2j*np.pi*freq[:, None]*mon["time"])
            p, q = time_dft @ scalar, time_dft @ flux
            distance = (mon["points"] @ directions).T
            for j, wavenumber in enumerate(k):
                phase = np.exp(1j*wavenumber*distance)
                pattern[j] += sign*mon["spacing"]*(phase @ q[j] + directions[axis]*(phase @ p[j]))
        # Same field normalization, outward normals and angular phase as FDTD.
        pattern *= (k*self.eta0)[:, None] * (1 if tm else -1)
        result = dict(phi=phi, freqs=freq, monitor_indices=sides)
        if src_index is not None or len(self.sources) == 1:
            idx = 0 if src_index is None else src_index
            if not 0 <= idx < len(self.sources):
                raise ValueError("Invalid normalization source index")
            _, view = self._analysis()
            source = view.sources[idx]
            waveform = (source["broadband_reference_drive"] if source["broadband"] else
                        view._g(source, self.sample_times-self.sample_times[0]))
            spectrum = self.dt*np.exp(-2j*np.pi*freq[:, None]*self.sample_times) @ waveform
            good = abs(spectrum) > 1e-6*abs(spectrum).max()
            np.divide(pattern, spectrum[:, None], out=pattern, where=good[:, None])
            pattern[~good] = 0
            result["G_source"] = spectrum
        zero = np.zeros_like(pattern)
        if tm:
            result.update(Etheta=pattern, Hphi=pattern/self.eta0, Ephi=zero, Htheta=zero)
        else:
            result.update(Ephi=pattern, Htheta=-pattern/self.eta0, Etheta=zero, Hphi=zero)
        result["Ptheta"] = .5*result["Etheta"]*result["Hphi"]
        result["Pphi"] = .5*result["Ephi"]*result["Htheta"]
        return result

    def _analysis(self, monitor_index=None):
        """Adapt collocated DG samples to the existing FDTD spectral routines."""
        from types import SimpleNamespace
        from FDTD_2D_Ez import FDTD_2D_Ez
        from FDTD_2D_Hz import FDTD_2D_Hz
        records = {mon["index"]: mon for mon in self.monitor_results}
        solver = FDTD_2D_Ez if self.components[0][0] == "Ez" else FDTD_2D_Hz
        dx, dy = self.dx, self.dy
        if monitor_index is not None:
            mon = records[monitor_index]
            if mon["orientation"] == "point":
                raise ValueError("Power integration needs a line monitor")
            dx = dy = mon["spacing"]
            # FDTD's DFT accepts sample indices relative to the first recorded step.
            start = 0 if not len(mon["time"]) else round((mon["time"][0]-self.sample_times[0])/self.dt)
            records[monitor_index] = dict(mon, it0=start, it1=start+len(mon["time"]))
        drives = []
        for source in self.sources:
            s = source.copy()
            if s["broadband"]:
                if "modal_weights" not in s:
                    raise ValueError("Run the solver before analyzing its broadband port")
                # FDTD integrates uniformly sampled aperture products. Fold the
                # actual DG quadrature weights into the profiles passed to it.
                spacing = dx if s["kind"] == "waveguide-y" else dy
                factor = np.sqrt(s["modal_weights"]/spacing)
                reference = s["broadband_reference_drive"]
                grid = np.arange(len(reference)+1)*self.dt
                s["broadband_reference_drive"] = np.interp(self.sample_times, grid,
                    np.r_[reference, 0.], left=0., right=0.)
                s["broadband_electric_profiles"] = s["modal_scalar"]*factor
                s["broadband_magnetic_profiles"] = s["modal_flux"]*factor
            drives.append(s)
        t_first = self.sample_times[0] if hasattr(self, "sample_times") else self.dt
        view = SimpleNamespace(dt=self.dt, Nt=self.Nt, eta0=self.eta0, dx=dx, dy=dy, sources=drives,
                               _monitor_result_by_index=records.__getitem__,
                               _source_geometry_factor=lambda s: .5*s["aperture"]/self.eta0,
                               _g=lambda s,t: solver._g(self, s, t+t_first))
        return solver, view

    def calculate_line_monitor_power_fft(self, monitor_index, window=None, detrend=True, normal_sign=1.):
        solver, view = self._analysis(monitor_index)
        return solver.calculate_line_monitor_power_fft(view, monitor_index, window, detrend, normal_sign)

    def calculate_source_power_fft(self, source_index=0, window=None, detrend=True):
        solver, view = self._analysis()
        result = solver.calculate_source_power_fft(view, source_index, window, detrend)
        result["time"] += self.sample_times[0] if hasattr(self, "sample_times") else self.dt
        return result

    def power_spectrum(self, monitor_index, freqs, source_index, normal_sign=1., window=None, detrend=True):
        solver, view = self._analysis(monitor_index)
        return solver.power_spectrum(view, monitor_index, freqs, source_index, normal_sign, window, detrend)
