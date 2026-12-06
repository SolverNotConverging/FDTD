"""Both native backends consume the same dyadic schedule and face registers."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from tqdm import tqdm


class CPU:
    def __init__(self):
        try:
            from . import _kernel
        except ImportError as exc:
            raise ImportError("Build DGTD with python setup_cython.py build_ext --inplace") from exc
        self.kernel = _kernel
        self.stream = nullcontext()

    def upload(self, value):
        return np.ascontiguousarray(value).reshape(-1)

    def output(self, shape):
        return np.empty(shape, dtype=np.float64)

    def capture(self, dst, src):
        dst.reshape(-1)[:] = src

    def launch(self, name, n, *args):
        getattr(self.kernel, name)(*args)

    def finish(self):
        pass


class CUDA:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        root = Path(__file__).parent
        code = (root / "maxwell.h").read_text() + "\n" + (root / "kernels.cu").read_text()
        mod = cp.RawModule(code=code)
        self.kernels = {name: mod.get_function(name) for name in ("cells", "faces", "probes", "polarization")}
        self.staging = []

    def output(self, shape, dtype=np.float64):
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if not size:
            return np.empty(shape, dtype)
        return np.ndarray(shape, dtype, buffer=self.cp.cuda.alloc_pinned_memory(size))

    def upload(self, value):
        host = np.ascontiguousarray(value).reshape(-1)
        buf = self.output(host.shape, host.dtype)
        buf[:] = host
        gpu = self.cp.empty(host.shape, host.dtype)
        if host.size:
            rt = self.cp.cuda.runtime
            rt.memcpyAsync(gpu.data.ptr, buf.ctypes.data, buf.nbytes,
                           rt.memcpyHostToDevice, self.stream.ptr)
            self.staging.append(buf)
        return gpu

    def capture(self, dst, src):
        rt = self.cp.cuda.runtime
        rt.memcpyAsync(dst.ctypes.data, src.data.ptr, dst.nbytes,
                       rt.memcpyDeviceToHost, self.stream.ptr)

    def launch(self, name, n, *args):
        self.kernels[name](((n + 127)//128,), (128,), (np.int32(n), *args),
                           stream=self.stream)

    def finish(self):
        self.stream.synchronize()
        self.staging.clear()


def advance(sim, plan, state, source_data, probe_cells, weights, stride, history, progress,
            pole_offsets, pole_params, pole_state):
    ticks, cell_groups, face_groups, operators = plan
    ncell, nodes, components = state.shape
    m = np.int32(components)
    shape_args = (m, np.int32(nodes), np.int32(sim.mesh.basis.faces.shape[1]))
    tick = sim.dt / ticks
    backend = CUDA() if sim.backend == "cuda" else CPU()
    upload = backend.upload
    with backend.stream:
        try:
            u = upload(state)
            slope = upload(np.zeros_like(state))
            reg = upload(np.zeros((ncell, components, sim.mesh.basis.faces.shape[1], 3)))
            grad, speed, loss, geom, period, links = map(upload, operators)
            pml = np.int32(sim.pml is not None)
            profile = upload(sim.pml if pml else np.zeros(1))
            memory = upload(sim._pml_memory)
            memory_slope = upload(np.zeros_like(sim._pml_memory))
            poles = upload(pole_state)
            pole_args = (upload(pole_offsets), upload(pole_params), poles)
            starts, sources, table, face_starts, face_sources = map(upload, source_data)
            volume_args = (u, slope, reg, grad, speed, loss, geom, starts, sources, table,
                           pml, profile, memory, memory_slope, *pole_args)
            face_args = (u, slope, reg, period, links, geom, pml, face_starts, face_sources)
            cells = [(p, upload(ids)) for p, ids in cell_groups]
            faces = [(p, upload(ids)) for p, ids in face_groups]
            steps = (sim.Nt + stride - 1)//stride if history else 0
            snapshots = backend.output((steps, *state.shape))
            polarization_history = None
            if steps and sim.components[0][0] == "Ez" and pole_offsets[-1]:
                polarization_history = backend.output((steps, ncell, nodes))
                p_out = upload(np.zeros((ncell, nodes)))
            samples = backend.output((sim.Nt, len(probe_cells), components))
            final = backend.output(state.shape)
            if pole_offsets[-1]:
                final_poles = backend.output(pole_state.shape)
            if pml:
                final_memory = backend.output(sim._pml_memory.shape)
            if len(probe_cells):
                probe_args = (m, np.int32(nodes), upload(probe_cells), upload(weights), u,
                              upload(np.zeros((len(probe_cells), components))))
            for step in tqdm(range(sim.Nt), disable=not progress, desc="DGTD"):
                start = sim.time + step*sim.dt
                for k in range(ticks):
                    end = k+1
                    for p, ids in cells:
                        if k % p == 0:
                            backend.launch("cells", len(ids), ids, *shape_args, np.int32(0),
                                           p*tick, start+k*tick, *volume_args)
                    for p, ids in faces:
                        if end % p == 0:
                            backend.launch("faces", len(ids), ids, *shape_args, np.int32(end),
                                           np.int32(p), tick, start+(end-0.5*p)*tick, *face_args)
                    for p, ids in cells:
                        if end % p == 0:
                            backend.launch("cells", len(ids), ids, *shape_args, np.int32(1),
                                           p*tick, start+(end-0.5*p)*tick, *volume_args)
                if history and step % stride == 0:
                    backend.capture(snapshots[step//stride], u)
                    if polarization_history is not None:
                        backend.launch("polarization", ncell*nodes, np.int32(nodes), *pole_args, p_out)
                        backend.capture(polarization_history[step//stride], p_out)
                if len(probe_cells):
                    backend.launch("probes", len(probe_cells), *probe_args)
                    backend.capture(samples[step], probe_args[-1])
            backend.capture(final, u)
            if pole_offsets[-1]:
                backend.capture(final_poles, poles)
            if pml:
                backend.capture(final_memory, memory)
        finally:
            # Single completion fence, after all kernels and pinned copies.
            backend.finish()
    if pml:
        sim._pml_memory = final_memory
    return final, snapshots, samples, (final_poles if pole_offsets[-1] else pole_state), polarization_history
