"""Affine simplex geometry and nodal field interpolation. Face f is opposite vertex f."""
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def rectangle(x_range, y_range, nx, ny, path=None, shapes=(), tolerance=None):
    """Read a planar Gmsh mesh or generate one with matching opposite edges."""
    if sys.platform == "win32":
        # Gmsh initialization changes process-wide Windows console handling.
        # Isolate it so redirected FDTD progress streams remain usable.
        with TemporaryDirectory() as folder:
            output = Path(folder)/"mesh.npz"
            python = Path(sys.executable)
            # Windows venv launchers start a second interpreter. Use the GUI
            # launcher when available so that child also runs without a console.
            if python.name.lower() == "python.exe" and python.with_name("pythonw.exe").is_file():
                python = python.with_name("pythonw.exe")
            command = [python, __file__, str(x_range), str(y_range), str(nx), str(ny),
                       str(path) if path is not None else "", str(output)]
            try:
                subprocess.run(command, input=json.dumps([shapes, tolerance]), text=True, check=True,
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.CalledProcessError as exc:
                if sys.stderr is not None:
                    sys.stderr.write(exc.stderr or exc.stdout or "")
                raise
            with np.load(output) as data:
                return tuple(data[key] for key in data.files)
    return _gmsh_mesh(x_range, y_range, nx, ny, path, shapes, tolerance)


def _fitted_surfaces(model, x, y, nx, ny, shapes, tolerance):
    """Partition the CAD surfaces before meshing. Later objects own overlaps."""
    cad = model.occ
    domain = cad.addRectangle(0, 0, 0, x, y)
    objects = []
    for kind, coords, wall in shapes:
        if kind == "circle":
            cx, cy, radius = coords
            surface = cad.addDisk(cx, cy, 0, radius, radius)
        else:
            vertices = [cad.addPoint(px, py, 0) for px, py in coords]
            lines = [cad.addLine(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1])]
            surface = cad.addPlaneSurface([cad.addCurveLoop(lines)])
        objects.append((2, surface))
    _, ancestry = cad.fragment([(2, domain)], objects)
    owners = {tag: -1 for dim, tag in ancestry[0] if dim == 2}
    for i, fragments in enumerate(ancestry[1:]):
        for dim, tag in fragments:
            if dim == 2 and tag in owners:
                owners[tag] = i
    cad.synchronize()
    live = {tag: i for tag, i in owners.items() if i < 0 or not shapes[i][2]}
    if not live:
        raise ValueError("The objects cover the entire simulation domain")
    walls = {}
    for _, edge in model.getEntities(1):
        adjacent, _ = model.getAdjacencies(1, edge)
        if any(tag in live for tag in adjacent):
            for tag in adjacent:
                if tag in owners and tag not in live:
                    walls[edge] = owners[tag]
    cad.remove([(2, tag) for _, tag in model.getEntities(2) if tag not in live], recursive=True)
    cad.synchronize()
    h = min(x/nx, y/ny)
    model.mesh.setSize(model.getEntities(0), h)
    for _, edge in model.getEntities(1):
        length = cad.getMass(1, edge)
        if model.getType(1, edge) in ("Ellipse", "Circle"):
            # Use 32 chords by default. An explicit sagitta controls the fit.
            lower, upper = model.getParametrizationBounds(1, edge)
            sweep = upper[0] - lower[0]
            angle = 2*np.pi/32
            if tolerance is not None:
                radius = length/sweep
                angle = min(np.pi/4, 4*np.arcsin(np.sqrt(min(tolerance/radius, 1.)/2)))
            segments = max(1, int(np.ceil(sweep/angle-1e-10)),
                           int(np.ceil(length/h)))
        else:
            cx, cy, _ = cad.getCenterOfMass(1, edge)
            tol = 1e-10*max(x, y)
            if min(abs(cx), abs(cx-x)) < tol:
                segments = max(1, round(length*ny/y))
            elif min(abs(cy), abs(cy-y)) < tol:
                segments = max(1, round(length*nx/x))
            else:
                continue
        model.mesh.setTransfiniteCurve(edge, segments+1)
    return live, walls


def _gmsh_mesh(x_range, y_range, nx, ny, path, shapes=(), tolerance=None):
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
        if shapes:
            live, walls = _fitted_surfaces(gmsh.model, x_range, y_range, nx, ny, shapes, tolerance)
            gmsh.model.mesh.generate(2)
        elif path is None:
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
        elements, triangles = gmsh.model.mesh.getElementsByType(2)
        # Node tags in a Gmsh model need not be dense or ordered.
        permutation = tags.argsort()
        cells = permutation[np.searchsorted(tags[permutation], triangles)].reshape(-1, 3)
        points = xyz.reshape(-1, 3)
        if np.ptp(points[cells.ravel(), 2]) > 1e-12*max(x_range, y_range):
            raise ValueError("The triangular mesh must lie in an xy plane")
        if not shapes:
            return points[:, :2].copy(), cells
        order_by_tag = elements.argsort()
        regions = np.empty(len(cells), dtype=int)
        for tag, owner in live.items():
            ids, _ = gmsh.model.mesh.getElementsByType(2, tag)
            regions[order_by_tag[np.searchsorted(elements[order_by_tag], ids)]] = owner
        edges = []
        for tag, owner in walls.items():
            _, ends = gmsh.model.mesh.getElementsByType(1, tag)
            indices = permutation[np.searchsorted(tags[permutation], ends)].reshape(-1, 2)
            edges.extend((a, b, owner) for a, b in indices)
        return points[:, :2].copy(), cells, regions, np.asarray(edges, dtype=int).reshape(-1, 3)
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
    def set_order(self, order):
        from .basis import reference
        self.basis = reference(self.points.shape[1], order)
        self.nodes = self.basis.barycentric @ self.points[self.cells]

    def __setstate__(self, state):
        vars(self).update(state)
        if "basis" not in state:
            self.set_order(1)

    def __call__(self, preset=None, **options):
        """Configure the solver's mesh, or return its current mesh with no arguments."""
        if preset is None and not options:
            return self
        return self._solver()._mesh_with_options(preset, options)

    def __getstate__(self):
        return {key: val for key, val in vars(self).items() if key != "_solver"}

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
        from .basis import reference
        self.basis = reference(dim, 1)

    def locate(self, point):
        cell, bary = self.locate_barycentric(point)
        return cell, self.basis.values(bary)

    def locate_barycentric(self, point):
        weights = np.einsum("cnd,cd->cn", self.grad, point - self.nodes[:, 0])
        weights[:, 0] += 1
        hits = np.flatnonzero(np.all(weights >= -1e-11, axis=1))
        if not len(hits):
            raise ValueError(f"Point {point} is outside the DG mesh")
        cell = hits[0]
        return cell, weights[cell]


if __name__ == "__main__":
    x, y, nx, ny, path, output = sys.argv[1:]
    shapes, tolerance = json.load(sys.stdin)
    data = _gmsh_mesh(float(x), float(y), int(nx), int(ny), path or None, shapes, tolerance)
    np.savez(output, *data)
