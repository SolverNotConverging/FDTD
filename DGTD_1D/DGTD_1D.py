import numpy as np

from FDTD_1D import FDTD_1D
from DGTD_common.mesh import Mesh
from DGTD_common.solver import Solver, count, positive


class DGTD_1D(Solver):
    """P1 Maxwell elements along z, with normalized Hx as in FDTD_1D."""
    suggest_dx_dt = staticmethod(FDTD_1D.suggest_dx_dt)
    components = (("Ey", 1), ("Hx", -1))

    def __init__(self, z_range, Nz, f_max, Nt, dt=None, subpixel=1, *, nodes=None, backend="cpu"):
        self.z_range, self.Nz = positive(z_range, "z_range"), count(Nz, "Nz")
        self.dz = self.z_range / self.Nz
        self.subpixel = count(subpixel, "subpixel")
        z = np.linspace(0, self.z_range, self.Nz+1) if nodes is None else np.asarray(nodes)
        if (z.shape != (self.Nz+1,) or z[0] != 0 or z[-1] != self.z_range
                or not np.all(np.diff(z) > 0)):
            raise ValueError("nodes must increase from 0 to z_range and have length Nz+1")
        cells = np.column_stack((np.arange(self.Nz), np.arange(1, self.Nz+1)))
        mesh = Mesh(z[:, None], cells, 1)
        self.z_Ey = self.z_Hx = mesh.nodes[..., 0]
        self._initialize(mesh, f_max, Nt, dt, backend)

        self.Nf = min(100, self.Nt)
        self.frequencies = np.linspace(0., self.f_max, self.Nf)
        self.REF = np.zeros(self.Nf, dtype=complex)
        self.TRN = np.zeros_like(self.REF)
        self.SRC = np.zeros_like(self.REF)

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
        if isinstance(region, slice):
            self._assign(region, mat)
        else:
            lo, hi = sorted(region)
            self._fill(lambda p: (lo <= p[:,0]) & (p[:,0] <= hi), subpixel, mat)

    def add_source(self, src_position, amplitude=1., t0=None, tw=None, is_show=False):
        if isinstance(src_position, (int, np.integer)):
            if not 0 < src_position < self.Nz:
                raise ValueError("Source index must be an interior node")
            src_position = self.mesh.points[src_position, 0]
        if not 0 < src_position < self.z_range:
            raise ValueError("Source must be inside the interval")
        cell, weights = self.mesh.locate([src_position])
        self._add_drive([(cell, weights, 1.)], amplitude, t0, tw, None, None, directional=True)
        self._diagnostic_points = [self.mesh.points[1], self.mesh.points[-2]]
        if is_show:
            from matplotlib import pyplot as plt
            t = np.arange(self.Nt)*self.dt
            center, width = self.sources[-1]["t0"], self.sources[-1]["tw"]
            plt.plot(t, amplitude*np.exp(-((t-center)/width)**2))
            plt.xlabel("Time (s)")
            plt.ylabel("Source amplitude")
            plt.show()
