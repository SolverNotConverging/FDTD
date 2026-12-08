"""Common public operations for the interval, TMz and TEz Maxwell solvers."""
from dataclasses import replace
from collections.abc import Mapping
from collections import defaultdict
import operator
import os
import pickle
import tempfile
import weakref

import numpy as np

from FDTD_common.material import Material
from .operators import assemble
from .runtime import advance


def count(value, name):
    value = operator.index(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


class _PendingMesh:
    """Keep sim.mesh(options) and sim.mesh.nodes compatible before the first build."""
    def __init__(self, solver):
        self.solver = solver

    def __call__(self, preset=None, **options):
        if preset is None and not options and not self.solver._mesh_dirty:
            return self.solver.mesh
        return self.solver._mesh_with_options(preset, options)

    def __getattr__(self, name):
        return getattr(self(), name)


_FIELD_NAMES = frozenset(("Ez", "Hx", "Hy", "Hz", "Ex", "Ey", "Dz", "Bx", "By", "Bz", "Dx", "Dy"))
_MESH_VALUES = _FIELD_NAMES | {"relative", "damping", "wall", "dt", "pml", "z_Ey", "z_Hx",
                               "_cell_material", "_dispersive", "_pole_state", "_pml_memory"}


class Solver:
    eps0 = 8.85e-12
    mu0 = 4e-7 * np.pi
    c0 = 1 / np.sqrt(eps0*mu0)
    eta0 = np.sqrt(mu0/eps0)

    def __getattribute__(self, name):
        if name in _MESH_VALUES and vars(self).get("_mesh_dirty", False):
            self._configure_mesh()
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        if name in _FIELD_NAMES and vars(self).get("_mesh_dirty", False):
            self._configure_mesh()
        object.__setattr__(self, name, value)

    @property
    def mesh(self):
        if vars(self).get("_mesh_dirty", False):
            return _PendingMesh(self)
        mesh = vars(self)["mesh"]
        mesh._solver = weakref.ref(self)
        return mesh

    @mesh.setter
    def mesh(self, value):
        vars(self)["mesh"] = value

    def _mesh_with_options(self, preset, options):
        """Accept FEM-style mesh keywords or a reusable dictionary of the same options."""
        config = options.pop("config", None)
        if isinstance(preset, Mapping):
            if config is not None:
                raise ValueError("Pass one mesh configuration")
            config, preset = preset, None
        if config is not None:
            if not isinstance(config, Mapping):
                raise TypeError("mesh config must be a mapping")
            if preset is not None:
                options["preset"] = preset
            duplicates = options.keys() & config.keys()
            if duplicates:
                raise ValueError(f"Repeated mesh options: {', '.join(sorted(duplicates))}")
            return self._configure_mesh(**{**config, **options})
        return self._configure_mesh(preset, **options)

    def _mesh_resolution(self, preset, resolution, max_element_size, wavelength_elements,
                         element_order, extents, current):
        if self.time:
            raise ValueError("Configure the mesh before advancing the fields")
        if sum(v is not None for v in (preset, resolution, max_element_size, wavelength_elements)) > 1:
            raise ValueError("Choose one mesh preset, resolution, max_element_size or wavelength_elements")
        if preset is not None:
            density = {"extremely coarse": 8, "extra coarse": 10, "coarser": 12, "coarse": 14,
                       "normal": 16, "fine": 20, "finer": 24, "extra fine": 32, "extremely fine": 40}
            name = " ".join(str(preset).lower().replace("_", " ").replace("-", " ").split())
            if name not in density:
                raise ValueError(f"Unknown mesh preset {preset!r}")
            wavelength_elements = density[name]/element_order
        if wavelength_elements is not None:
            max_element_size = self.c0/(self.f_max*positive(wavelength_elements, "wavelength_elements"))
        if max_element_size is not None:
            size = positive(max_element_size, "max_element_size")
            return tuple(max(1, int(np.ceil(length/size))) for length in extents)
        if resolution is None:
            return current
        values = np.atleast_1d(resolution)
        if values.shape != (len(extents),):
            raise ValueError(f"Expected {len(extents)} resolution value(s)")
        return tuple(count(v, "resolution") for v in values)

    def _initialize(self, f_max, Nt, dt, backend):
        self._mesh_dirty = True
        self.f_max = positive(f_max, "f_max")
        self.Nt = count(Nt, "Nt")
        self._requested_dt = None if dt is None else positive(dt, "dt")
        self.time = 0.0
        self.materials = {}
        for name in ("vacuum", "PEC", "PMC"):
            self.add_material(name, kind="ordinary" if name == "vacuum" else name)
        self.periodic = ""
        self.boundaries = [self._wall_code("PEC")] * (2*(len(self.components)-1))
        self.sources = []
        self._diagnostic_points = []
        self.monitors = []
        self.monitor_results = []
        self.config(backend)

    def _allocate_mesh(self, mesh):
        self._mesh_dirty = False
        self.mesh = mesh
        cells, m, dim = mesh.nodes.shape
        self.relative = np.ones((cells, dim+1))
        self.damping = np.zeros_like(self.relative)
        self.wall = np.zeros(cells, dtype=np.int32)
        self._cell_material = np.full(cells, self.materials['vacuum'], dtype=object)
        self.pml = None
        self._pml_memory = np.zeros(1)
        self._dispersive = {}
        self._pole_state = {}
        for name, sign in self.components:
            setattr(self, name, np.zeros((cells, m)))
            setattr(self, ("D" if name[0] == "E" else "B")+name[1], np.zeros((cells,m)))
        self.dt = self._requested_dt or min(0.45/(self.c0*mesh.face_ratio.sum(axis=1)).min(),
                                            0.05/self.f_max)

    def state_dict(self):
        self.mesh()
        return dict(vars(self))

    def plot_mesh(self, *, ax=None, color_by="material", unit="m", show=True):
        """Draw elements and boundary edges. Use color_by='lts' for local steps in ps.

        Return the Matplotlib (figure, axes). Set show=False to save or compose the plot.
        """
        from .plotting import plot_mesh
        return plot_mesh(self, ax=ax, color_by=color_by, unit=unit, show=show)

    def load_state_dict(self, state):
        if not isinstance(state, dict) or any(name not in state for name, _ in self.components):
            raise ValueError("Expected a DGTD state dictionary with matching field components")
        vars(self).clear()
        vars(self).update(state)
        vars(self).setdefault("_mesh_dirty", False)
        vars(self).setdefault("element_order", self.mesh.basis.order)
        if len(self.components) == 3:
            vars(self).setdefault("_explicit_resolution", True)
        if len(self.components) == 2 and "_base_nodes" not in state:
            self._base_nodes = self.mesh.points[:, 0].copy()
            for source in self.sources:
                cell, weights, _ = source["locations"][0]
                source["position"] = float(weights @ self.mesh.nodes[cell, :, 0])
        if len(self.components) == 2 and "_nominal_nz" not in state:
            self._nominal_nz = self.Nz
            self._index_nodes = self._base_nodes
            self._explicit_grid = self._base_nodes is not None

    def has_dispersion(self):
        return bool(self._dispersive)

    def save(self, path, include_histories=True):
        """Checkpoint fields, materials, sources, mesh, monitors and auxiliary memory."""
        state = self.state_dict()
        if not include_histories:
            for key, value in tuple(state.items()):
                if key.endswith("_history") and isinstance(value, np.ndarray):
                    state[key] = value[:0].copy()
            state.update(Nt_rec=0, history_times=np.empty(0))
        fd, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)))
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump((type(self).__name__, state), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    @classmethod
    def load(cls, path):
        """Resume a trusted DGTD checkpoint of this polarization."""
        with open(path, "rb") as f:
            name, state = pickle.load(f)
        if name != cls.__name__:
            raise ValueError(f"Checkpoint contains {name}, expected {cls.__name__}")
        obj = cls.__new__(cls)
        obj.load_state_dict(state)
        return obj

    @classmethod
    def animate_npz(cls, path, fps=60, **options):
        return cls.load(path).show_animation(fps=fps, **options)

    def show_animation(self, fps=20, dynamic_clim=False, clim_smooth=.2, pad=1e-12):
        """Animate the scalar field at the discontinuous element nodes."""
        from matplotlib import pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.tri import Triangulation

        if not getattr(self, "Nt_rec", 0):
            raise ValueError("Run with field histories enabled before animating")
        name = self.components[0][0]
        fields = getattr(self, name+"_history")
        fig, ax = plt.subplots()
        limit = max(abs(fields).max(), np.finfo(float).eps)
        x = self.mesh.nodes[..., 0]
        if self.mesh.points.shape[1] == 1:
            # One separate line segment per element keeps both interface traces.
            from matplotlib.collections import LineCollection
            perm = np.argsort(self.mesh.basis.barycentric[:,1])
            x = x[:,perm]
            artist = LineCollection(np.stack((x, fields[0][:,perm]), axis=-1))
            ax.add_collection(artist)
            ax.set(xlim=(0, self.z_range), ylim=(-limit, limit), xlabel="z (m)", ylabel=name)
            def draw(i):
                artist.set_segments(np.stack((x, fields[i][:,perm]), axis=-1))
        else:
            nodes = self.mesh.nodes.reshape(-1, 2)
            ids = np.arange(len(nodes)).reshape(self.mesh.nodes.shape[:2])
            tri = Triangulation(*nodes.T, triangles=ids[:, self.mesh.basis.display_triangles].reshape(-1,3))
            artist = ax.tripcolor(tri, fields[0].ravel(), shading="gouraud",
                                  cmap="RdBu_r", vmin=-limit, vmax=limit)
            fig.colorbar(artist, ax=ax, label=name)
            ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
            def draw(i):
                artist.set_array(fields[i].ravel())
        scale = max(abs(fields[0]).max(), pad)
        def update(i):
            nonlocal scale
            draw(i)
            if dynamic_clim:
                scale = max(pad, (1-clim_smooth)*scale + clim_smooth*abs(fields[i]).max())
                if self.mesh.points.shape[1] == 1:
                    ax.set_ylim(-scale, scale)
                else:
                    artist.set_clim(-scale, scale)
            ax.set_title(f"t = {self.history_times[i]:.4g} s")
        animation = FuncAnimation(fig, update, frames=len(fields), interval=1000/positive(fps,"fps"))
        plt.show()
        return animation

    def config(self, backend="cpu"):
        backends = {"cpu": "cpu", "cython": "cpu", "gpu": "cuda", "cuda": "cuda"}
        if backend not in backends:
            raise ValueError("backend must be cpu/cython or gpu/cuda")
        self.backend = backends[backend]
        return self

    def _wall_code(self, kind):
        kind = kind.lower()
        if kind in ("absorbing", "a"):
            return 3
        if kind not in ("pec", "electric", "e", "pmc", "magnetic", "m"):
            raise ValueError("Boundary must be PEC, PMC or absorbing")
        electric = kind in ("pec", "electric", "e")
        return 1 if electric == (self.components[0][0] != "Hz") else 2

    def add_material(self, name, epsilon_r=1., mu_r=1., sigma_e=0., sigma_m=0.,
                     kind="ordinary", **poles):
        mat = Material(name, epsilon_r, mu_r, sigma_e, sigma_m, kind, **poles)
        self.materials[name] = mat
        return mat

    def get_material(self, material):
        return material if isinstance(material, Material) else self.materials[material]

    def _resolve(self, ER, MR, material, sigma_e, sigma_m):
        if isinstance(ER, str) and material is None:
            if isinstance(MR, str) and MR.upper() == ER.upper():
                MR = None
            material, ER = ER, None
        if material is not None:
            if any(v is not None for v in (ER, MR, sigma_e, sigma_m)):
                raise ValueError("Choose either a named material or direct material constants")
            mat = self.get_material(material)
        else:
            if ER is None or MR is None:
                raise ValueError("Supply ER and MR or a material")
            mat = Material("object", ER, MR, 0 if sigma_e is None else sigma_e,
                           0 if sigma_m is None else sigma_m)
        return mat

    def _assign(self, mask, mat):
        self._cell_material[mask] = mat
        if mat.has_dispersion or self._dispersive:
            for cell in np.atleast_1d(np.arange(len(self.wall))[mask]):
                if self._dispersive.get(cell) == mat:
                    continue
                self._pole_state.pop(cell, None)
                if mat.has_dispersion:
                    self._dispersive[cell] = mat
                else:
                    self._dispersive.pop(cell, None)
        self.wall[mask] = 0 if mat.kind == "ordinary" else self._wall_code(mat.kind)
        for j, (name, _) in enumerate(self.components):
            axis = "xyz".index(name[1].lower())
            if name.startswith("E"):
                rel, sigma, base = mat.epsilon_r, mat.sigma_e, self.eps0
            else:
                rel, sigma, base = mat.mu_r, mat.sigma_m, self.mu0
            self.relative[mask, j] = rel[axis]
            self.damping[mask, j] = sigma[axis] / (base*rel[axis])

    def _fill(self, mask_at, subpixel, mat):
        """Average ordinary materials over equal-volume subelements."""
        n = self.subpixel if subpixel is None else count(subpixel, "subpixel")
        if n == 1:
            self._assign(mask_at(self.mesh.centers), mat)
            return
        vertices = self.mesh.points[self.mesh.cells]
        inside = np.zeros(len(vertices), dtype=np.int64)
        if vertices.shape[1] == 2:
            for t in (np.arange(n)+.5)/n:
                inside += mask_at((1-t)*vertices[:, 0]+t*vertices[:, 1])
            total = n
        else:
            for i in range(n):
                for j in range(n-i):
                    shifts = (1/3, 2/3) if i+j < n-1 else (1/3,)
                    for s in shifts:
                        a, b = (i+s)/n, (j+s)/n
                        inside += mask_at((1-a-b)*vertices[:, 0]+a*vertices[:, 1]+b*vertices[:, 2])
            total = n*n
        if mat.kind != "ordinary":
            self._assign(inside*2 >= total, mat)
            return
        self._assign(inside == total, mat)
        groups = {}
        for k in np.flatnonzero((inside > 0) & (inside < total)):
            groups.setdefault((self._cell_material[k], inside[k]), []).append(k)
        for (previous, hits), cells in groups.items():
            fraction = hits/total
            if previous.kind != "ordinary":
                if fraction < .5:
                    continue
                previous = self.materials["vacuum"]
            bulk = {key: (1-fraction)*np.asarray(getattr(previous,key)) + fraction*np.asarray(getattr(mat,key))
                    for key in ("epsilon_r","mu_r","sigma_e","sigma_m")}
            poles = {}
            for kind, key in (("debye","delta_epsilon"), ("lorentz","delta_epsilon"), ("drude","omega_p")):
                poles[kind] = [replace(p, **{key: np.asarray(getattr(p,key)) *
                    (np.sqrt(weight) if kind == "drude" else weight)})
                    for medium, weight in ((previous,1-fraction), (mat,fraction)) for p in getattr(medium,kind)]
            self._assign(cells, Material("subcell mixture", **bulk, **poles))

    def _add_drive(self, locations, amplitude, t0, tw, f_min, f_max, directional=False):
        tw = positive(0.5/self.f_max if tw is None else tw, "tw")
        t0 = float(4*tw if t0 is None else t0)
        fmax = positive(self.f_max if f_max is None else f_max, "source f_max")
        if f_min is not None and not 0 <= f_min <= fmax:
            raise ValueError("Source frequency bounds are out of order")
        if not np.isfinite([t0, amplitude]).all():
            raise ValueError("Source time and amplitude must be finite")
        source = dict(locations=locations, amplitude=float(amplitude), directional=directional,
                      t0=t0, tw=tw, f_min=f_min, f_max=fmax, kind="point")
        self.sources.append(source)
        return source

    def _pack_poles(self):
        """One row per active electric pole/component, with cell-local P and J."""
        n, m, _ = self.mesh.nodes.shape
        counts = np.zeros(n, dtype=np.int32)
        params, memory = [], []
        rate = np.zeros(n)
        for cell, mat in sorted(self._dispersive.items()):
            rows = []
            for j, (name, _) in enumerate(self.components):
                if name[0] != "E":
                    continue
                d = "xyz".index(name[1].lower())
                inv_eps = 1./mat.epsilon_r[d]
                for p in mat.debye:
                    if p.delta_epsilon[d]:
                        rows.append((j, 0, p.delta_epsilon[d], p.tau[d], 0., inv_eps))
                        rate[cell] += (1+p.delta_epsilon[d]*inv_eps)/p.tau[d]
                for p in (*mat.drude, *mat.lorentz):
                    if hasattr(p, "omega_p"):
                        omega2, force = 0., p.omega_p[d]**2
                    else:
                        omega2 = p.omega_0[d]**2
                        force = p.delta_epsilon[d]*omega2
                    if force:
                        rows.append((j, 1, force, omega2, p.gamma[d], inv_eps))
                        rate[cell] += np.sqrt(omega2+force*inv_eps)+p.gamma[d]
            counts[cell] = len(rows)
            if rows:
                params.extend(rows)
                previous = self._pole_state.get(cell)
                memory.append(np.zeros((len(rows), m, 2)) if previous is None else previous)
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
        return (offsets, np.asarray(params) if params else np.zeros(1),
                np.concatenate(memory) if memory else np.zeros(1), rate)

    def _pack_sources(self):
        mesh = self.mesh
        n, m, dim = mesh.nodes.shape
        rows = defaultdict(list)
        from .excitations import advanced_loads, parameters
        sampled = []
        face_rows = defaultdict(list)
        for source in self.sources:
            if source["kind"] in ("sftf", "waveguide-x", "waveguide-y"):
                advanced_loads(self, source, rows, face_rows, sampled)
                continue
            params = parameters(source)
            for cell, weights, measure in source["locations"]:
                if self.wall[cell]:
                    raise ValueError("Source intersects a conducting element")
                rate = np.zeros((m, dim+1))
                # Inverse element mass acting on the point/line load vector.
                rate[:, 0] = ((mesh.basis.inverse_mass @ weights) * measure * source["amplitude"]
                              * self.c0 / (mesh.volume[cell]*self.relative[cell, 0]))
                if source["directional"]:
                    rate[:, 1] = rate[:, 0]*np.sqrt(self.relative[cell, 0]/self.relative[cell, 1])
                rows[cell].append(np.r_[params, rate.ravel()])
        def pack(rows, size):
            offsets = np.zeros(size+1, dtype=np.int32)
            entries = []
            for index in sorted(rows):
                offsets[index+1] = len(rows[index])
                entries.extend(rows[index])
            np.cumsum(offsets, out=offsets)
            return offsets, np.array(entries) if entries else np.zeros(1)

        starts, sources = pack(rows, n)
        face_starts, faces = pack(face_rows, n*(dim+1))
        return starts, sources, np.concatenate(sampled) if sampled else np.zeros(1), face_starts, faces

    def _finish_diagnostics(self, times, samples):
        pass

    def run(self, record_stride=1, is_include_history=True, *, progress=True):
        stride = count(record_stride, "record_stride")
        offsets, pole_params, pole_state, rates = self._pack_poles()
        plan = assemble(self, rates)
        state = np.stack([np.asarray(getattr(self, name), dtype=np.float64)*sign
                          for name, sign in self.components], axis=-1)
        if state.shape != (*self.mesh.nodes.shape[:2], len(self.components)):
            raise ValueError("DG component fields must have shape (elements, local nodes)")
        state[self.wall != 0] = 0
        source_data = self._pack_sources()
        probes = [self.mesh.locate(p) for mon in self.monitors for p in mon["points"]]
        probes.extend(self.mesh.locate(p) for p in self._diagnostic_points)
        ids = np.asarray([c for c, w in probes], dtype=np.int32)
        weights = np.asarray([w for c, w in probes])
        final, history, samples, pole_state, polarization_history = advance(self, plan, state, source_data, ids,
            weights, stride, is_include_history, progress, offsets, pole_params, pole_state)
        for cell in self._dispersive:
            if offsets[cell+1] > offsets[cell]:
                self._pole_state[cell] = pole_state[offsets[cell]:offsets[cell+1]]
        times = self.time + (np.arange(self.Nt)+1)*self.dt
        self.sample_times = times
        self.time = times[-1]
        self.record_stride = stride
        self.Nt_rec = len(history)
        self.history_times = times[::stride] if is_include_history else np.empty(0)
        for j, (name, sign) in enumerate(self.components):
            getattr(self, name)[:] = sign*final[..., j]
            if sign == -1:
                history[..., j] *= -1
            setattr(self, name+"_history", history[..., j])
            density_name = ("D" if name[0] == "E" else "B") + name[1]
            density = getattr(self, density_name)
            density[:] = self.relative[:, j, None]*getattr(self, name)
            if name.startswith("E") and offsets[-1]:
                for cell in self._dispersive:
                    for i in range(offsets[cell], offsets[cell+1]):
                        if int(pole_params[i, 0]) == j:
                            density[cell] += sign*pole_state[i, :, 0]
            if j == 0 and name in ("Ez", "Hz"):
                scalar_density = history[..., j]*self.relative[:, j, None]
                if polarization_history is not None:
                    scalar_density += polarization_history
                setattr(self, density_name+"_history", scalar_density)
        self.monitor_results = []
        offset = 0
        for mon in self.monitors:
            width = len(mon["points"])
            window = mon["window"]
            if window is None:
                selected = slice(0, self.Nt)
            else:
                indices = [int(v) if isinstance(v, (int, np.integer)) else round(v/self.dt)
                           for v in window]
                selected = slice(*np.clip(sorted(indices), 0, self.Nt))
            data = samples[selected, offset:offset+width]
            self.monitor_results.append(dict(mon, time=times[selected],
                **{name: data[..., j]*sign for j, (name, sign) in enumerate(self.components)}))
            offset += width
        if self._diagnostic_points:
            self._finish_diagnostics(times, samples[:, offset:])

    def add_point_monitor(self, *point, index=None):
        return self._monitor(np.asarray(point, dtype=float)[None, :], index, "point")

    def _monitor(self, points, index, orientation, window=None):
        used = {mon["index"] for mon in self.monitors}
        if index is None:
            index = 0
            while index in used:
                index += 1
        index = operator.index(index)
        if index < 0 or index in used:
            raise ValueError("Monitor index must be unique and non-negative")
        if points.shape[1] != len(self.components)-1:
            raise ValueError("Monitor dimension must match the mesh")
        self.monitors.append(dict(points=points, index=index, orientation=orientation,
                                  window=window))
        return index
