import numpy as np

from FDTD_1D import FDTD_1D
from DGTD_common.mesh import Mesh
from DGTD_common.basis import polynomial_order
from DGTD_common.solver import Solver, count, positive


class DGTD_1D(Solver):
    """Nodal Maxwell elements along z, with normalized Hx as in FDTD_1D."""
    suggest_dx_dt = staticmethod(FDTD_1D.suggest_dx_dt)
    components = (("Ey", 1), ("Hx", -1))

    def __init__(self, z_range, Nz, f_max, Nt, dt=None, subpixel=1, *, nodes=None, backend="cpu", element_order=3):
        self.z_range, self.Nz = positive(z_range, "z_range"), count(Nz, "Nz")
        self.dz = self.z_range / self.Nz
        self.element_order = polynomial_order(element_order)
        self._nominal_nz = self.Nz
        self._explicit_grid = nodes is not None
        self._index_nodes = None if nodes is None else np.array(nodes, dtype=float, copy=True)
        self.subpixel = count(subpixel, "subpixel")
        self._base_nodes = None if nodes is None else np.array(nodes, dtype=float, copy=True)
        if self._base_nodes is not None:
            z = self._base_nodes
            if (z.shape != (self.Nz+1,) or z[0] != 0 or z[-1] != self.z_range
                    or not np.all(np.diff(z) > 0)):
                raise ValueError("nodes must increase from 0 to z_range and have length Nz+1")
        self._initialize(f_max, Nt, dt, backend)

        self.Nf = min(100, self.Nt)
        self.frequencies = np.linspace(0., self.f_max, self.Nf)
        self.REF = np.zeros(self.Nf, dtype=complex)
        self.TRN = np.zeros_like(self.REF)
        self.SRC = np.zeros_like(self.REF)
        self._intervals = []

    def _configure_mesh(self, preset=None, *, resolution=None, max_element_size=None,
                        wavelength_elements=None, nodes=None, element_order=None):
        order = self.element_order if element_order is None else polynomial_order(element_order)
        nominal = self._nominal_nz
        default = (nominal+order-1)//order
        (nz,) = self._mesh_resolution(preset, resolution, max_element_size, wavelength_elements,
                                      order, (self.z_range,), (default,))
        if nodes is not None:
            if any(v is not None for v in (preset, resolution, max_element_size, wavelength_elements)):
                raise ValueError("Choose explicit nodes or a global mesh size")
            z = np.asarray(nodes, dtype=float)
            if (z.ndim != 1 or len(z) < 2 or z[0] != 0 or z[-1] != self.z_range
                    or not np.all(np.diff(z) > 0)):
                raise ValueError("nodes must increase from 0 to z_range")
            nz = len(z)-1
        elif self._base_nodes is not None and (self._explicit_grid or order == self.element_order) and all(
                v is None for v in (resolution, preset, wavelength_elements, max_element_size)):
            z = self._base_nodes
        else:
            z = np.linspace(0, self.z_range, nz+1)
        if any(v is not None for v in (nodes, resolution, max_element_size, preset, wavelength_elements)):
            self._explicit_grid = True
        self._base_nodes = z.copy()
        endpoints = np.unique([v for lo, hi, _, _ in self._intervals
                               for v in (lo, hi) if 0 < v < self.z_range])
        # Snap a material endpoint at an existing node without coarsening a user's graded mesh.
        right = np.searchsorted(z, endpoints)
        distance = np.minimum(z[right] - endpoints, endpoints - z[right-1])
        z = np.union1d(z, endpoints[distance > 8*np.finfo(float).eps*self.z_range])
        nz = len(z)-1
        old = vars(self).get("mesh")
        fields = {name: vars(self)[name] for name in ("Ey", "Hx", "Dy", "Bx")} if old else {}
        cells = np.column_stack((np.arange(nz), np.arange(1, nz+1)))
        mesh = Mesh(z[:, None], cells, 1)
        mesh.set_order(order)
        self._allocate_mesh(mesh)
        self.element_order = order
        self.z_Ey = self.z_Hx = self.mesh.nodes[..., 0]
        for lo, hi, mat, n in self._intervals:
            self._fill(lambda p: (lo <= p[:, 0]) & (p[:, 0] <= hi), n, mat)
        # Use the trace on the side containing the new element at shared vertices.
        if old is not None:
            interior = self.z_Ey + 1e-10*(mesh.centers-self.z_Ey)
            ids = np.clip(np.searchsorted(old.points[:,0], interior)-1, 0, len(old.cells)-1)
            t = (self.z_Ey-old.points[ids,0])/(old.points[ids+1,0]-old.points[ids,0])
            weights = old.basis.values(np.stack((1-t,t),axis=-1))
            for name, values in fields.items():
                getattr(self, name)[:] = (weights*values[ids]).sum(axis=-1)
        for source in self.sources:
            cell, weights = self.mesh.locate([source["position"]])
            source["locations"] = [(cell, weights, 1.)]
        if self.sources:
            self._diagnostic_points = [self.mesh.points[1], self.mesh.points[-2]]
        return self.mesh

    def _finish_diagnostics(self, times, samples):
        phase = self.dt*np.exp(-2j*np.pi*times[:, None]*self.frequencies)
        source = self.sources[0]
        locations = source["locations"]
        pulse = source["amplitude"]*np.exp(-((times-source['t0'])/source['tw'])**2)
        cells = [self.mesh.locate(p)[0] for p in self._diagnostic_points] + [locations[0][0]]
        for name, signal, cell in zip(("REF", "TRN", "SRC"), (samples[:, 0, 0], samples[:, 1, 0], pulse), cells):
            scale = (self.relative[cell, 1]/self.relative[cell, 0])**0.25
            history = np.cumsum(phase*(signal/scale)[:, None], axis=0) + getattr(self, name)
            setattr(self, name, history[-1].copy())
            setattr(self, name+"_history", history)

    def set_boundary(self, left="absorbing", right="absorbing"):
        self.boundaries = [self._wall_code(left), self._wall_code(right)]

    def add_object(self, ER=None, MR=None, region=None, subpixel=None, material=None,
                   sigma_e=None, sigma_m=None):
        mat = self._resolve(ER, MR, material, sigma_e, sigma_m)
        if self.time:
            raise ValueError("Define geometry before advancing the fields")
        if isinstance(region, slice):
            z = self._index_nodes
            ids = np.sort(np.arange(self.Nz if z is None else len(z)-1)[region])
            for group in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1):
                if group.size:
                    first, last = group[0], group[-1]+1
                    lo, hi = (first*self.dz, last*self.dz) if z is None else (z[first], z[last])
                    self._intervals.append((lo, hi, mat, 1))
        else:
            lo, hi = sorted(region)
            self._intervals.append((lo, hi, mat, subpixel))
        self._mesh_dirty = True

    def add_source(self, src_position, amplitude=1., t0=None, tw=None, is_show=False):
        if isinstance(src_position, (int, np.integer)):
            base = self._index_nodes
            if not 0 < src_position < (self.Nz if base is None else len(base)-1):
                raise ValueError("Source index must be an interior node")
            src_position = src_position*self.dz if base is None else base[src_position]
        if not 0 < src_position < self.z_range:
            raise ValueError("Source must be inside the interval")
        locations = [] if self._mesh_dirty else [(*self.mesh.locate([src_position]), 1.)]
        source = self._add_drive(locations, amplitude, t0, tw, None, None, directional=True)
        source["position"] = src_position
        if not self._mesh_dirty:
            self._diagnostic_points = [self.mesh.points[1], self.mesh.points[-2]]
        if is_show:
            from matplotlib import pyplot as plt
            center, width = self.sources[-1]["t0"], self.sources[-1]["tw"]
            t = (np.linspace(0., center+4*width, 512) if self._mesh_dirty and self._requested_dt is None
                 else np.arange(self.Nt)*(self._requested_dt or self.dt))
            plt.plot(t, amplitude*np.exp(-((t-center)/width)**2))
            plt.xlabel("Time (s)")
            plt.ylabel("Source amplitude")
            plt.show()
