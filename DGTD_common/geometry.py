"""Planar object geometry and boundary tags for affine DG meshes."""
from dataclasses import dataclass

import numpy as np

from .mesh import Mesh


def polygon_vertices(vertices):
    """Validate a simple perimeter before passing its line segments to Gmsh."""
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all():
        raise ValueError("Supply finite polygon vertices as (x, y) pairs")
    if len(v) and np.array_equal(v[0], v[-1]):
        v = v[:-1]
    if len(v) < 3 or len(np.unique(v, axis=0)) != len(v):
        raise ValueError("A polygon needs at least three distinct vertices in perimeter order")
    end = np.roll(v, -1, axis=0)
    direction = end - v
    offset = v[None, :, :] - v[:, None, :]
    side = direction[:, None, 0]*offset[..., 1] - direction[:, None, 1]*offset[..., 0]
    # Nonadjacent edges may neither cross nor touch.
    i, j = np.triu_indices(len(v), 2)
    keep = (i != 0) | (j != len(v)-1)
    i, j = i[keep], j[keep]
    lo, hi = np.minimum(v, end), np.maximum(v, end)
    overlap = np.all(np.maximum(lo[i], lo[j]) <= np.minimum(hi[i], hi[j]), axis=1)
    sign = np.sign(side)
    straddles_i = sign[i, j]*sign[i, (j+1) % len(v)] <= 0
    straddles_j = sign[j, i]*sign[j, (i+1) % len(v)] <= 0
    if np.any(overlap & straddles_i & straddles_j) or not np.any(side):
        raise ValueError("Polygon edges must enclose an area without self-intersections")
    return v


@dataclass
class Region:
    kind: str
    coords: list
    material: object
    wall: int
    impedance: float
    subpixel: int

    def inside(self, points):
        if self.kind == "circle":
            x, y, r = self.coords
            return np.linalg.norm(points - (x, y), axis=-1) <= r
        v = np.asarray(self.coords)
        end = np.roll(v, -1, axis=0)
        d = end - v
        p = points[..., None, :] - v
        cross = d[:, 0]*p[..., 1] - d[:, 1]*p[..., 0]
        # Count crossings of the ray to +x, including each crossing vertex once.
        y = points[..., None, 1]
        straddles = (v[:, 1] > y) != (end[:, 1] > y)
        crosses = straddles & ((cross > 0) == (d[:, 1] > 0))
        on_edge = (cross == 0) & ((p*(points[..., None, :]-end)).sum(axis=-1) <= 0)
        return np.logical_xor.reduce(crosses, axis=-1) | on_edge.any(axis=-1)

    def on_edges(self, endpoints, tol):
        if self.kind == "circle":
            x, y, r = self.coords
            return (abs(np.linalg.norm(endpoints-(x, y), axis=-1)-r) <= tol).all(axis=1)
        result = np.zeros(len(endpoints), dtype=bool)
        vertices = np.asarray(self.coords)
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            d = b-a
            t = np.clip(((endpoints-a) @ d)/(d @ d), 0., 1.)
            distances = np.linalg.norm(endpoints-(a+t[..., None]*d), axis=-1)
            result |= (distances <= tol).all(axis=1)
        return result


def cut_supplied_mesh(base, regions):
    """Keep supplied connectivity; excise fitted wall cells and recognize existing holes."""
    owners = np.full(len(base.cells), -1)
    for i, obj in enumerate(regions):
        owners[obj.inside(base.centers)] = i
    wall = np.array([obj.wall for obj in regions] + [0])[owners]
    live = wall == 0
    if not live.any():
        raise ValueError("The objects cover the entire simulation domain")
    c, f = np.where(live[:, None] & ((base.mates < 0) | ~live[np.maximum(base.mates, 0)//3]))
    edges = base.cells[c[:, None], base.face_vertices[f]]
    coords = base.points[edges]
    mates = base.mates[c, f]
    expected = np.where(mates >= 0, owners[np.maximum(mates, 0)//3], -1)
    labels = np.full(len(edges), -1)
    tol = 1e-9*np.ptp(base.points, axis=0).max()
    for i, obj in enumerate(regions):
        if obj.wall:
            fitted = obj.on_edges(coords, tol)
            if np.any((expected == i) & ~fitted):
                raise ValueError("Supplied mesh must have edges fitted to each conducting boundary")
            labels[fitted & ((mates < 0) | (expected == i))] = i
            if i == len(regions)-1 and not fitted.any() and not (owners == i).any():
                # A sub-element inclusion would otherwise silently disappear.
                center = (obj.coords[:2] if obj.kind == "circle" else np.mean(obj.coords, axis=0))
                try:
                    base.locate_barycentric(center)
                except ValueError:
                    continue
                raise ValueError("Supplied mesh does not resolve the conducting boundary")
    used = np.unique(base.cells[live])
    mesh = Mesh(base.points[used], np.searchsorted(used, base.cells[live]), 2)
    tagged = labels >= 0
    return mesh, np.column_stack((np.searchsorted(used, edges[tagged]), labels[tagged]))


def tag_faces(mesh, edges, regions):
    mesh.face_wall = np.zeros_like(mesh.mates)
    mesh.face_impedance = np.zeros(mesh.mates.shape)
    labels = {tuple(sorted((a, b))): owner for a, b, owner in edges}
    for c, f in zip(*np.where(mesh.mates < 0)):
        key = tuple(sorted(mesh.cells[c, mesh.face_vertices[f]]))
        if key in labels:
            obj = regions[labels.pop(key)]
            mesh.face_wall[c, f] = obj.wall
            mesh.face_impedance[c, f] = obj.impedance
    if labels:
        raise ValueError("Conductor edges must bound exactly one live element")


def transfer_fields(old, new):
    """Interpolate user-initialized nodal fields when setup changes the mesh."""
    names = [n for field, _ in old.components
             for n in (field, ("D" if field[0] == "E" else "B")+field[1])]
    names = [n for n in names if np.any(getattr(old, n))]
    if not names:
        return
    if old.mesh.basis.order == new.mesh.basis.order and np.array_equal(old.mesh.nodes, new.mesh.nodes):
        for name in names:
            np.copyto(getattr(new, name), getattr(old, name))
        return
    from matplotlib.tri import Triangulation
    base = old.mesh
    finder = Triangulation(*base.points.T, triangles=base.cells).get_trifinder()
    # At old discontinuities select the trace approached from the new element.
    interior = new.mesh.nodes + 1e-9*(new.mesh.centers[:, None] - new.mesh.nodes)
    cells = finder(*interior.transpose(2, 0, 1))
    live = cells >= 0
    ids = cells[live]
    delta = new.mesh.nodes[live] - base.nodes[ids, 0]
    weights = np.einsum("cnd,cd->cn", base.grad[ids], delta)
    weights[:, 0] += 1
    weights = base.basis.values(weights)
    for name in names:
        getattr(new, name)[live] = (getattr(old, name)[ids]*weights).sum(axis=1)
