"""Assemble nodal face lifts, impedance traces, and dyadic time-step groups."""
import numpy as np


def _periodic_faces(mesh, mates, axes):
    """Match translated boundary edges and retain their endpoint permutation."""
    dim = mesh.points.shape[1]
    m = dim + 1
    for d, axis in enumerate("xy"[:dim]):
        if axis not in axes:
            continue
        lo, hi = mesh.points[:, d].min(), mesh.points[:, d].max()
        tol = (hi - lo) * 1e-10
        sides = [[], []]
        for c, f in zip(*np.where(mates == -1)):
            xyz = mesh.nodes[c, mesh.face_vertices[f]]
            for side, coord in enumerate((lo, hi)):
                if np.all(abs(xyz[:, d] - coord) <= tol):
                    tangential = np.delete(xyz, d, axis=1).ravel()
                    sides[side].append((tuple(sorted(tangential)), c*m+f))
        low, high = map(sorted, sides)
        if not low or len(low) != len(high):
            raise ValueError(f"Periodic {axis} boundaries need matching faces")
        for (a, i), (b, j) in zip(low, high):
            if not np.allclose(a, b, rtol=0, atol=1e-10*np.ptp(mesh.points, axis=0).max()):
                raise ValueError(f"Periodic {axis} boundaries need matching vertices")
            mates.flat[i], mates.flat[j] = j, i


def local_steps(sim, pole_rates):
    """Compute the synchronized interval and each element's dyadic CFL level."""
    mesh = sim.mesh
    speed = sim.c0 / sim.relative
    loss = sim.damping
    active = sim.wall == 0
    if not active.any():
        raise ValueError("The mesh contains no propagating elements")
    speed_max = np.sqrt(speed[:, 0] * speed[:, 1:].max(axis=1))
    p = mesh.basis.order
    # Simplex trace inverse bound relative to P1.
    dim = mesh.points.shape[1]
    trace_factor = (p+1)*(p+dim)/(2*(1+dim))
    rate = trace_factor * speed_max * mesh.face_ratio.sum(axis=1) + loss.max(axis=1) + pole_rates
    if sim.pml is not None:
        rate += sim.pml[:, :, 2].max(axis=1)
    limit = 0.45 / rate
    dt = sim._requested_dt or min(limit[active].max(), 0.05/sim.f_max)
    levels = np.zeros(len(active), dtype=int)
    levels[active] = np.maximum(0, np.ceil(np.log2(dt / limit[active]) - 1e-12)).astype(int)
    if levels.max() > 30:
        raise ValueError("dt requires more than 30 local subcycling levels")
    return float(dt), levels


def assemble(sim, pole_rates):
    mesh = sim.mesh
    count, nodes, dim = mesh.nodes.shape
    m = dim+1
    speed = sim.c0 / sim.relative
    loss = sim.damping
    active = sim.wall == 0
    dt, levels = local_steps(sim, pole_rates)
    ticks = 1 << int(levels.max())
    period = (ticks >> levels).astype(np.int32)
    mates = mesh.mates.copy()
    if any(a not in "xy"[:dim] for a in sim.periodic):
        raise ValueError("Invalid periodic axis")
    _periodic_faces(mesh, mates, sim.periodic)
    c, f = np.indices(mates.shape)
    other = np.maximum(mates, 0) // m
    bc = np.zeros_like(mates)
    exterior = mates < 0
    normals = mesh.normal[exterior]
    axis = np.argmax(abs(normals), axis=1)
    positive = normals[np.arange(len(axis)), axis] > 0
    bc[exterior] = np.asarray(sim.boundaries)[2*axis + positive]
    if hasattr(mesh, "face_wall"):
        tagged = mesh.face_wall != 0
        bc[tagged] = mesh.face_wall[tagged]
    bc[~exterior] = sim.wall[other[~exterior]]
    other = np.where(bc, c, other)
    vertices = mesh.basis.faces[f]
    remote = mesh.basis.faces[np.maximum(mates, 0) % m].copy()
    if dim == 2:
        # Compare oriented tangents; also works for translated periodic pairs.
        edge = mesh.nodes[c, vertices[:, :, -1]] - mesh.nodes[c, vertices[:, :, 0]]
        remote_edge = mesh.nodes[other, remote[:, :, -1]] - mesh.nodes[other, remote[:, :, 0]]
        reverse = np.sum(edge * remote_edge, axis=-1) < 0
        remote[reverse] = remote[reverse, ::-1]
    remote = np.where(bc[:, :, None] != 0, vertices, remote)
    links = np.concatenate((other[:, :, None], bc[:, :, None], vertices, remote), axis=2)
    normal = mesh.normal
    def impedance(index):
        return np.sqrt(speed[index, 0] / np.sum(normal**2 * speed[index, 1:], axis=2))
    right_z = impedance(other)
    if hasattr(mesh, "face_impedance"):
        # Zero incoming ghost with exterior impedance Zs gives p* = Zs q*n.
        surface = mesh.face_impedance > 0
        right_z[surface] = mesh.face_impedance[surface]
    left_z = impedance(c)
    # Face records hold normal, left/right impedance, face measure divided
    # by volume, and the reciprocal impedance sum for the upwind flux.
    geom = np.concatenate((normal, left_z[:, :, None], right_z[:, :, None],
                           mesh.face_ratio[:, :, None], (1/(left_z+right_z))[:, :, None]), axis=2)
    deriv = np.stack(mesh.basis.derivatives, axis=-1)
    face_period = np.minimum(period[:, None], period[other])
    def groups(periods, mask):
        return [(int(p), np.flatnonzero((periods == p) & mask).astype(np.int32))
                for p in np.unique(periods[mask])]
    sim.dt = float(dt)
    sim.lts_levels = levels
    sim.local_dt = dt / (1 << levels)
    return (ticks, groups(period, active), groups(face_period, np.broadcast_to(active[:, None], mates.shape)),
            [deriv, mesh.grad[:, 1:], mesh.basis.lift, speed, loss, geom, period, links.astype(np.int32)])
