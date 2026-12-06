from os import PathLike

import numpy as np

from .mesh import Mesh, rectangle
from .solver import Solver, count, positive


class Planar(Solver):
    def __init__(self, x_range, y_range, Nx, Ny, f_max, Nt, f_min=None, dt=None, subpixel=1, *,
                 mesh=None, backend="cpu"):
        self.x_range, self.y_range = positive(x_range, "x_range"), positive(y_range, "y_range")
        self.Nx, self.Ny = count(Nx, "Nx"), count(Ny, "Ny")
        self.dx, self.dy = self.x_range/self.Nx, self.y_range/self.Ny
        self.subpixel = count(subpixel, "subpixel")
        self.f_min = f_min
        if mesh is None or isinstance(mesh, (str, PathLike)):
            data = rectangle(self.x_range, self.y_range, self.Nx, self.Ny, path=mesh)
        else:
            data = mesh
        self._initialize(Mesh(*data, dim=2), f_max, Nt, dt, backend)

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
        self._pml_memory = np.zeros((n, 3, 2, 2))

    def add_rectangle(self, ER=None, MR=None, x_position=None, y_position=None,
                      subpixel=None, material=None, sigma_e=None, sigma_m=None):
        lo = (min(x_position), min(y_position))
        hi = (max(x_position), max(y_position))
        mat = self._resolve(ER, MR, material, sigma_e, sigma_m)
        self._fill(lambda p: np.all((lo <= p) & (p <= hi), axis=1), subpixel, mat)

    def add_circle(self, ER=None, MR=None, center=None, radius=None, nsub=None, subpixel=None,
                   material=None, sigma_e=None, sigma_m=None):
        r2 = positive(radius, "radius")**2
        mat = self._resolve(ER, MR, material, sigma_e, sigma_m)
        self._fill(lambda p: np.sum((p-center)**2, axis=1) <= r2,
                   nsub if subpixel is None else subpixel, mat)

    def add_triangle(self, ER=None, MR=None, vertices=None, subpixel=None, material=None,
                     sigma_e=None, sigma_m=None):
        a, b, c = np.asarray(vertices, dtype=float)
        inverse = np.linalg.inv(np.column_stack((b-a, c-a)))
        def inside(points):
            w = (points-a) @ inverse.T
            return (w.min(axis=1) >= 0) & (w.sum(axis=1) <= 1)
        self._fill(inside, subpixel, self._resolve(ER, MR, material, sigma_e, sigma_m))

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

    def _line_load(self, start, end):
        # Split at every triangle crossing. The midpoint rule integrates a P1
        # basis exactly on each subsegment, including lines on shared edges.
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
        panels = max(1, int(np.ceil(max(delta/np.array([self.dx, self.dy])))))
        cuts = np.unique(np.r_[np.linspace(0., 1., panels+1), lo[intersects], hi[intersects]])
        length = np.linalg.norm(delta)
        loads = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b-a > 1e-13:
                cell, w = mesh.locate(start+0.5*(a+b)*delta)
                loads.append((cell, w, (b-a)*length))
        return loads

    def add_source(self, kind, x, y, amplitude=1., t0=None, tw=None, f_min=None, f_max=None,
                   mode_index=0, modes_to_show=4, eig_guess=None, is_show=False, angle=None,
                   broadband=False, frequency_mode_pairs=None):
        from .excitations import waveform
        kind = kind.lower()
        modal = kind in ("waveguide-x", "waveguide-y")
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
            cell, w = self.mesh.locate(start)
            locations = [(cell, w, min(self.dx, self.dy))]
        elif kind == "sftf":
            locations = []
        elif (kind == "line-soft" or modal) and np.any(start != end):
            if modal and (end-start)[int(kind == "waveguide-y")] != 0:
                raise ValueError("Waveguide aperture must be perpendicular to the launch axis")
            locations = self._line_load(start, end)
        else:
            raise ValueError("Invalid source kind or aperture geometry")
        source = self._add_drive(locations, amplitude, t0, tw, low, high)
        aperture = self.dx*self.dy if kind == "point" else np.linalg.norm(end-start)
        source.update(kind=kind, aperture=2*(end-start).sum() if kind == "sftf" else aperture,
                      broadband=bool(broadband), mode_index=int(mode_index), eig_guess=eig_guess,
                      frequency_mode_pairs=frequency_mode_pairs, bounds=(start, end), angle=angle,
                      _preview_modes=bool(is_show and modal), modes_to_show=modes_to_show)
        if is_show:
            from matplotlib import pyplot as plt
            t = np.arange(self.Nt)*self.dt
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
