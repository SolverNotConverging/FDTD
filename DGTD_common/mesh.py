"""Affine P1 elements. Face f is opposite local vertex f."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def rectangle(x_range, y_range, nx, ny, path=None):
    """Read a planar Gmsh mesh or generate one with matching opposite edges."""
    if sys.platform == "win32":
        # Gmsh initialization changes process-wide Windows console handling.
        # Isolate it so redirected FDTD progress streams remain usable.
        with TemporaryDirectory() as folder:
            output = Path(folder)/"mesh.npz"
            subprocess.run([sys.executable, __file__, str(x_range), str(y_range),
                            str(nx), str(ny), str(path) if path is not None else "",
                            str(output)], check=True)
            with np.load(output) as data:
                return data["points"], data["cells"]
    return _gmsh_mesh(x_range, y_range, nx, ny, path)


def _gmsh_mesh(x_range, y_range, nx, ny, path):
    import gmsh

    owned = not gmsh.isInitialized()
    if owned:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    previous = gmsh.model.getCurrent()
    terminal = gmsh.option.getNumber("General.Terminal")
    order = gmsh.option.getNumber("Mesh.ElementOrder")
    recombine = gmsh.option.getNumber("Mesh.RecombineAll")
    try:
        gmsh.model.add("dgtd_" + uuid4().hex)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        if path is None:
            geo = gmsh.model.geo
            size = min(x_range / nx, y_range / ny)
            points = [geo.addPoint(x, y, 0, size) for x, y in
                      [(0, 0), (x_range, 0), (x_range, y_range), (0, y_range)]]
            edges = [geo.addLine(points[i], points[(i + 1) % 4]) for i in range(4)]
            geo.addPlaneSurface([geo.addCurveLoop(edges)])
            geo.synchronize()
            for edge, count in zip(edges, (nx, ny, nx, ny)):
                gmsh.model.mesh.setTransfiniteCurve(edge, count + 1)
            gmsh.model.mesh.generate(2)
        else:
            gmsh.merge(str(path))
        if list(gmsh.model.mesh.getElementTypes(2)) != [2] or gmsh.model.getDimension() != 2:
            raise ValueError("DGTD needs a two-dimensional first-order triangle mesh")
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        _, triangles = gmsh.model.mesh.getElementsByType(2)
        # Node tags in a Gmsh model need not be dense or ordered.
        permutation = tags.argsort()
        cells = permutation[np.searchsorted(tags[permutation], triangles)].reshape(-1, 3)
        points = xyz.reshape(-1, 3)
        if np.ptp(points[cells.ravel(), 2]) > 1e-12*max(x_range, y_range):
            raise ValueError("The triangular mesh must lie in an xy plane")
        return points[:, :2].copy(), cells
    finally:
        gmsh.model.remove()
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.option.setNumber("Mesh.RecombineAll", recombine)
        gmsh.option.setNumber("General.Terminal", terminal)
        if previous:
            gmsh.model.setCurrent(previous)
        if owned:
            gmsh.finalize()


class Mesh:
    def __init__(self, points, cells, dim):
        points = np.asarray(points, dtype=float)
        cells = np.asarray(cells)
        m = dim + 1
        if (points.ndim != 2 or points.shape[1] != dim or not np.isfinite(points).all()
                or cells.ndim != 2 or cells.shape[1] != m or not len(cells)
                or cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(points)):
            raise ValueError("Expected finite vertex coordinates and valid simplex connectivity")
        self.points, self.cells = points.copy(), cells.copy()
        self.nodes = points[cells]
        jac = self.nodes[:, 1:] - self.nodes[:, :1]
        self.volume = np.abs(np.linalg.det(jac)) / dim
        if np.any(self.volume == 0):
            raise ValueError("Degenerate mesh element")
        rest = np.linalg.inv(jac).transpose(0, 2, 1)
        self.grad = np.concatenate((-rest.sum(axis=1, keepdims=True), rest), axis=1)
        norm = np.linalg.norm(self.grad, axis=2)
        self.normal = -self.grad / norm[:, :, None]
        self.face_ratio = dim * norm
        self.centers = self.nodes.mean(axis=1)
        self.face_vertices = np.array([np.delete(np.arange(m), f) for f in range(m)])
        faces = self.cells[:, self.face_vertices].reshape(-1, dim)
        _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("Non-manifold mesh face")
        ordered = np.argsort(inverse.ravel(), kind="stable")
        starts = np.cumsum(counts) - counts
        first = ordered[starts[counts == 2]]
        second = ordered[starts[counts == 2] + 1]
        mates = np.full(len(faces), -1, dtype=np.int32)
        mates[first], mates[second] = second, first
        self.mates = mates.reshape(-1, m)

    def locate(self, point):
        weights = np.einsum("cnd,cd->cn", self.grad, point - self.nodes[:, 0])
        weights[:, 0] += 1
        hits = np.flatnonzero(np.all(weights >= -1e-11, axis=1))
        if not len(hits):
            raise ValueError(f"Point {point} is outside the DG mesh")
        cell = hits[0]
        return cell, weights[cell]


if __name__ == "__main__":
    x, y, nx, ny, path, output = sys.argv[1:]
    points, cells = _gmsh_mesh(float(x), float(y), int(nx), int(ny), path or None)
    np.savez(output, points=points, cells=cells)
