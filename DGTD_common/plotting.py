"""Draw the element connectivity used by the DGTD kernels."""
import numpy as np


def plot_mesh(sim, *, ax, color_by, unit, show):
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Patch
    from .operators import local_steps

    scales = {"m": 1., "cm": 1e2, "mm": 1e3, "um": 1e6}
    if unit not in scales:
        raise ValueError("unit must be m, cm, mm or um")
    mesh = sim.mesh
    nodes = mesh.points[mesh.cells] * scales[unit]
    line = nodes.shape[2] == 1
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 2.2) if line else (6.5, 6), layout="constrained")
    fig = ax.figure
    handles = []
    facecolors = "#f3f7f8"
    if color_by == "material":
        materials = list(dict.fromkeys(sim._cell_material))
        colors = {mat: ("#f3f7f8" if mat.name == "vacuum" else plt.get_cmap("Set2")(i % 8))
                  for i, mat in enumerate(materials)}
        facecolors = [colors[mat] for mat in sim._cell_material]
        if len(materials) > 1 or materials[0].name != "vacuum":
            handles.extend(Patch(facecolor=colors[m], edgecolor="#536776", label=m.name) for m in materials)
    elif color_by == "lts":
        dt, levels = local_steps(sim, sim._pack_poles()[-1])
        active = sim.wall == 0
        tiers = np.unique(levels[active])
        colors = dict(zip(tiers, plt.get_cmap("GnBu")(np.linspace(.25, .87, len(tiers)))))
        facecolors = [colors[l] if live else "#aaaaaa" for l, live in zip(levels, active)]
        handles.extend(Patch(facecolor=colors[l], label=f"{dt*1e12/(1 << l):.4g} ps") for l in tiers)
    elif color_by is not None:
        raise ValueError("color_by must be 'material', 'lts' or None")
    if line:
        z = nodes[..., 0]
        x = z[:, [0, 1, 1, 0]]
        polygons = np.stack((x, np.broadcast_to([0., 0., 1., 1.], x.shape)), axis=2)
        ax.set(ylim=(-.6, 1.6), yticks=[], xlabel=f"z ({unit})")
    else:
        polygons = nodes
        ax.set(aspect="equal", xlabel=f"x ({unit})", ylabel=f"y ({unit})")
    ax.add_collection(PolyCollection(polygons, facecolors=facecolors, edgecolors="#536776", linewidths=.4))
    if not line and hasattr(mesh, "face_wall"):
        for code, label, color in ((sim._wall_code("PEC"), "PEC", "#a34424"),
                                   (sim._wall_code("PMC"), "PMC", "#69458b"), (3, "SIBC", "#206640")):
            c, f = np.where(mesh.face_wall == code)
            if len(c):
                edges = nodes[c[:, None], mesh.face_vertices[f]]
                artist = LineCollection(edges, colors=color, linewidths=1.5, label=label)
                ax.add_collection(artist)
                handles.append(artist)
    ax.autoscale_view()
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    if show:
        plt.show()
    return fig, ax
