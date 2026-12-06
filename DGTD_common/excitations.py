"""Incident traces and paired electric/magnetic aperture loads for nodal DG."""
import numpy as np
from scipy.linalg import eigh
from .basis import interval_quadrature, reference

from FDTD_common.broadband import (align_modal_anchor_phases, synthesize_modal_drives,
                                  validate_frequency_mode_pairs)


def parameters(source):
    return (source["t0"], source["tw"], -1 if source["f_min"] is None else source["f_min"],
            source["f_max"])


def waveform(s, t):
    center, width, low, high = parameters(s)
    pulse = np.exp(-((t-center)/width)**2)
    if low < 0:
        return s["amplitude"]*pulse
    if low == high:
        pulse = -np.expm1(-np.maximum(0, (t-center)*high)**3)
    return s["amplitude"]*pulse*np.sin(np.pi*(low+high)*(t-center))


def _incident_faces(sim, source, faces):
    mesh = sim.mesh
    lo, hi = source["bounds"]
    inside = np.all((mesh.centers >= lo) & (mesh.centers <= hi), axis=1)
    mates = mesh.mates
    outer = (mates < 0) & (getattr(mesh, "face_wall", 0) == 0)
    if np.any(outer & inside[:, None]):
        raise ValueError("The TF/SF box must be surrounded by scattered-field elements")
    cross = (mates >= 0) & (inside[:, None] != inside[np.maximum(mates, 0)//3])
    cells, sides = np.where(cross)
    if not cells.size:
        raise ValueError("TF/SF box encloses no mesh interface")
    medium = sim.relative[cells[0]]
    if (not np.allclose(sim.relative[cells], medium) or sim.wall[cells].any()
            or sim.damping[cells].any() or any(int(c) in sim._dispersive for c in cells)):
        raise ValueError("The TF/SF interface needs one lossless nondispersive background")
    direction = np.array([np.cos(source["angle"]), np.sin(source["angle"])])
    speed = sim.c0*np.sqrt(np.sum(direction**2/medium[1:])/medium[0])
    q = sim.c0*direction/(speed*medium[1:])
    for cell, face in zip(cells, sides):
        signed = source["amplitude"]*(1 if inside[cell] else -1)
        normal = mesh.normal[cell, face]
        for a, vertex in enumerate(mesh.basis.faces[face]):
            params = list(parameters(source))
            params[0] += mesh.nodes[cell, vertex] @ direction/speed
            faces[3*cell+face].append((*params, signed, signed*(q@normal), signed*q[0], a))


def _aperture_modes(sim, source, axis, frequencies, indices, xi):
    """Galerkin transverse Helmholtz pencil for the actual aperture materials."""
    segments = source["locations"]
    guess = source["eig_guess"]
    lengths = np.array([item[2] for item in segments])
    cells = np.array([item[0] for item in segments])
    wall_codes = np.where(cells < 0, -cells, sim.wall[np.maximum(cells, 0)])
    live_cells = np.maximum(cells, 0)
    # Uniform cross-section nodes plus actual material transitions. Mesh-edge
    # intersections in homogeneous material can be arbitrarily close together.
    edges = np.r_[0., np.cumsum(lengths)]
    nominal = (sim.dy, sim.dx)[axis]
    order = source.get("port_order", 1)
    changes = (np.any(np.diff(sim.relative[live_cells], axis=0) != 0, axis=1)
               | (np.diff(wall_codes) != 0))
    # Align FEM element ends to injection segment ends so each quadrature panel
    # sees one polynomial. Retain each distinct material or wall transition.
    boundaries = np.r_[0., edges[1:-1][changes], edges[-1]]
    breaks = [0.]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        count = max(1, round((hi-lo)/(order*nominal)))
        targets = np.linspace(lo, hi, count+1)[1:-1]
        for target in targets:
            right = np.searchsorted(edges, target)
            nearest = min(edges[right-1:right+1], key=lambda x: abs(x-target))
            if breaks[-1] < nearest < hi:
                breaks.append(nearest)
        breaks.append(hi)
    breaks = np.asarray(breaks)
    if order == 1 and len(breaks) == 2:
        midpoint = edges[1:-1][np.argmin(abs(edges[1:-1]-edges[-1]/2))]
        breaks = np.array([0., midpoint, edges[-1]])
    widths = np.diff(breaks)
    nodes = np.r_[(breaks[:-1,None] + widths[:,None]*np.arange(order)/order).ravel(), breaks[-1]]
    midpoints = (breaks[:-1]+breaks[1:])/2
    material_segments = np.searchsorted(edges[1:], midpoints)
    n = len(nodes)
    line = reference(1, order)
    sequence = np.argsort(line.barycentric[:, 1])
    block_order = np.ix_(sequence, sequence)
    base = line.mass[block_order]
    derivative = line.derivatives[0]
    stiffness = (derivative.T @ line.mass @ derivative)[block_order]
    stiff = np.zeros((n, n))
    mass = np.zeros_like(stiff)
    longitudinal = np.zeros_like(stiff)
    live = np.zeros(n, bool)
    fixed = np.zeros(n, bool)
    scalar_wall = sim._wall_code("PEC")
    ends = [pos[1-axis] for pos in source["bounds"]]
    domain = (sim.y_range, sim.x_range)[axis]
    exterior = np.isclose(ends, [0., domain], rtol=0, atol=1e-12*domain)
    periodic = all(exterior) and "yx"[axis] in sim.periodic
    for side, node in enumerate((0, -1)):
        wall = sim.boundaries[2*(1-axis)+side] if exterior[side] else scalar_wall
        fixed[node] = wall == 1 and not periodic
    for i, (segment, length) in enumerate(zip(material_segments, widths)):
        cell = live_cells[segment]
        block = slice(i*order, (i+1)*order+1)
        if wall_codes[segment]:
            if wall_codes[segment] == 1:
                fixed[block] = True
            continue
        live[block] = True
        material = sim.relative[cell]
        mass[block, block] += length*base*material[0]
        longitudinal[block, block] += length*base/material[axis+1]
        stiff[block, block] += stiffness/(length*material[2-axis])
    expand = np.arange(n)
    if periodic:
        expand[-1] = 0
        transform = np.eye(n-1)[expand]
        mass, longitudinal, stiff = (transform.T @ a @ transform for a in (mass,longitudinal,stiff))
        live[0] |= live[-1]
        fixed[0] |= fixed[-1]
        live, fixed = live[:-1], fixed[:-1]
    active = np.flatnonzero(live & ~fixed)
    if not active.size:
        raise ValueError("Port has no active transverse degrees of freedom")
    sub = np.ix_(active, active)
    profiles, effective = [], []
    positions = (edges[:-1,None]+lengths[:,None]*xi).ravel()
    parent = np.minimum(np.searchsorted(breaks[1:], positions), len(widths)-1)
    x = (positions-breaks[parent])/widths[parent]
    evaluation = line.values(np.column_stack((1-x, x)))[:, sequence]
    local_nodes = order*parent[:,None]+np.arange(order+1)
    source["port_element_edges"] = breaks
    for frequency, index in zip(frequencies, indices):
        k = 2*np.pi*frequency/sim.c0
        beta2, vectors = eigh(k*k*mass[sub]-stiff[sub], longitudinal[sub])
        propagating = np.flatnonzero(beta2 > 1e-12*k*k)[::-1]
        if guess is not None:
            propagating = propagating[np.argsort(abs(np.sqrt(beta2[propagating])/k-guess))]
        if index < 0 or index >= len(propagating):
            raise ValueError(f"Mode {index} is cut off or unavailable at {frequency:g} Hz")
        j = propagating[index]
        p = np.zeros(len(live))
        p[active] = vectors[:, j]
        p = p[expand]
        p /= p[np.argmax(abs(p))]
        effective.append(np.sqrt(beta2[j])/k)
        profiles.append((evaluation*p[local_nodes]).sum(axis=1))
        if source.get("_preview_modes"):
            from matplotlib import pyplot as plt
            fig, ax = plt.subplots()
            for mi in sorted(set(range(min(source["modes_to_show"], len(propagating)))) | {int(index)}):
                profile = np.zeros(len(live))
                profile[active] = vectors[:, propagating[mi]]
                profile /= profile[np.argmax(abs(profile))]
                ax.plot(nodes, profile[expand], label=f"Mode {mi}")
            ax.set(xlabel="Distance along aperture (m)", ylabel=sim.components[0][0],
                   title=f"{frequency/1e9:g} GHz")
            ax.legend()
            plt.show()
    return np.array(profiles), np.array(effective), cells, lengths


def _modal_loads(sim, source, rows, sampled):
    axis = 0 if source["kind"] == "waveguide-x" else 1
    # A legacy single-panel P1 aperture needs an interior FEM degree of freedom.
    if source.get("port_order", 1) == 1 and len(source["locations"]) == 1:
        source["locations"] = sim._line_load(*source["bounds"], modal=True)
    segments = source["locations"]
    if source["broadband"]:
        freqs, indices = validate_frequency_mode_pairs(source["frequency_mode_pairs"],
            f_min=source["f_min"], f_max=source["f_max"], dt=sim.dt)
    else:
        high, low = source["f_max"], source["f_min"]
        freqs = np.array([high if low is None else (low+high)/2])
        indices = [source["mode_index"]]
    xi, quadrature = interval_quadrature(max(source.get("port_order", 1), sim.mesh.basis.order))
    nquad = len(xi)
    p, neff, cells, lengths = _aperture_modes(sim, source, axis, freqs, indices, xi)
    live_cells = np.maximum(cells, 0)
    q = p*neff[:, None]/np.repeat(sim.relative[live_cells, axis+1], nquad)
    blocked = np.repeat((cells < 0) | (sim.wall[live_cells] != 0), nquad)
    p[:, blocked] = 0.
    q[:, blocked] = 0.
    weights = (lengths[:,None]*quadrature).ravel()
    source["aperture"] = np.sum(p[0]*q[0]*weights)
    source["n_eff"] = float(neff[0])
    source["mode_positions"] = (np.cumsum(lengths)[:, None]-lengths[:, None]*(1-xi)).ravel()
    source["scalar_profile"], source["normal_flux_profile"] = p[0], q[0]
    if source["broadband"]:
        p, q, _ = align_modal_anchor_phases(p, q)
        t = np.arange(sim.Nt)*sim.dt
        data = synthesize_modal_drives(time=t, waveform=waveform(source,t), frequencies=freqs,
            electric_profiles=p, magnetic_profiles=q, n_effs=neff, half_cell=0., c0=sim.c0,
            magnetic_time_offset=0.)
        scalar, flux = data["electric"], data["magnetic"]
        source.update(broadband_frequencies=freqs, broadband_mode_indices=indices,
                      broadband_interpolated_frequencies=data["interpolated_frequencies"],
                      broadband_n_effs=neff, broadband_reference_drive=data["reference"],
                      modal_weights=weights, modal_scalar=p, modal_flux=q)
    offset = sum(map(len, sampled))
    for i, (cell, midpoint, length) in enumerate(segments):
        if cell < 0 or sim.wall[cell]:
            continue
        for a, x in enumerate(xi):
            vertex = midpoint + (x-.5)*length*sim.mesh.grad[cell, :, 1-axis]
            load = (sim.mesh.basis.inverse_mass @ sim.mesh.basis.values(vertex)
                    * length*quadrature[a]*sim.c0/sim.mesh.volume[cell])
            position = nquad*i+a
            for component in (0, axis+1):
                rate = np.zeros((len(load), 3))
                rate[:, component] = load/sim.relative[cell, component]
                if source["broadband"]:
                    data = flux[:, position] if component == 0 else scalar[:, position]
                    params = (0., -sim.dt, offset, len(data))
                    sampled.append(data)
                    offset += len(data)
                else:
                    profile = q if component == 0 else p
                    rate *= source["amplitude"]*profile[0, position]
                    params = parameters(source)
                rows[cell].append(np.r_[params, rate.ravel()])
    source["_preview_modes"] = False


def advanced_loads(sim, source, rows, face_rows, sampled):
    if source["kind"] == "sftf":
        _incident_faces(sim, source, face_rows)
    else:
        _modal_loads(sim, source, rows, sampled)
