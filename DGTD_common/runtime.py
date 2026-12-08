"""Both native backends consume the same dyadic schedule and face registers."""
from contextlib import nullcontext
from functools import lru_cache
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

    def zeros(self, size):
        return np.zeros(size, dtype=np.float64)

    def output(self, shape):
        return np.empty(shape, dtype=np.float64)

    def capture(self, dst, src):
        dst.reshape(-1)[:] = src

    def launch(self, name, n, *args):
        getattr(self.kernel, name)(*args)

    def make_step(self, sim, ticks, tick, shape, cells, faces, volume_args, face_args,
                  probe_args, samples):
        _, _, _, period, links, _, _, starts, sources = face_args
        stepper = self.kernel.Stepper(ticks, tick, *shape, cells, faces, *volume_args,
                                     period, links, starts, sources)

        def step(index):
            stepper.advance(sim.time + index*sim.dt)
            if probe_args:
                self.kernel.probes(*probe_args, samples[index].reshape(-1))
        return step

    def finish(self):
        pass


@lru_cache(maxsize=32)
def _cuda_kernels(device, components, nodes, trace, pml):
    import cupy as cp

    root = Path(__file__).parent
    code = (root / "maxwell.h").read_text() + "\n" + (root / "kernels.cu").read_text()
    mod = cp.RawModule(code=code, options=("-std=c++14", f"-DDG_COMPONENTS={components}",
                       f"-DDG_NODES={nodes}", f"-DDG_TRACE={trace}", f"-DDG_PML={int(pml)}"),
                       name_expressions=("cells<false>", "cells<true>"))
    kernels = {name: mod.get_function(name) for name in ("faces", "probes", "polarization", "next_step")}
    kernels["predict"] = mod.get_function("cells<false>")
    kernels["commit"] = mod.get_function("cells<true>")
    return kernels


class CUDA:
    def __init__(self, components, nodes, trace, pml):
        import cupy as cp

        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.cell_width = 1 << (nodes-1).bit_length()
        self.kernels = _cuda_kernels(cp.cuda.Device().id, components, nodes, trace, pml)
        self.staging = []

    def zeros(self, size):
        return self.cp.zeros(size, dtype=np.float64)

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
        if name in ("predict", "commit", "faces"):
            args += self.time_args
        threads = n*self.cell_width if name in ("predict", "commit") else n
        self.kernels[name](((threads + 127)//128,), (128,), (np.int32(n), *args),
                           stream=self.stream)

    def make_step(self, sim, ticks, tick, shape, cells, faces, volume_args, face_args,
                  probe_args, samples):
        clock = self.cp.zeros(1, dtype=np.int32)
        # Large LTS trees are cheaper to submit directly than to instantiate.
        capture = sim.Nt >= 8 and ticks <= 128 and hasattr(self.stream, "begin_capture")
        self.time_args = (clock, sim.time if capture else 0., sim.dt if capture else 0.)
        nprobe = samples.shape[1]
        if nprobe:
            # Flush at most 128 records or 1 MiB per transfer (at least one record).
            capacity = min(sim.Nt, 128, max(1, (1 << 20)//samples[0].nbytes)) if capture else 1
            buffer = self.cp.empty(capacity*samples[0].size, dtype=np.float64)
            probe_args += (buffer, clock, np.int32(capacity))

        def submit(start):
            for k in range(ticks):
                end = k+1
                for p, ids in cells:
                    if k % p == 0:
                        self.launch("predict", len(ids), ids, p*tick,
                                    start+k*tick, *volume_args)
                for p, ids in faces:
                    if end % p == 0:
                        self.launch("faces", len(ids), ids, np.int32(end), np.int32(p), tick,
                                    start+(end-0.5*p)*tick, *face_args)
                for p, ids in cells:
                    if end % p == 0:
                        self.launch("commit", len(ids), ids, p*tick,
                                    start+(end-0.5*p)*tick, *volume_args)
            if nprobe:
                self.launch("probes", nprobe, *probe_args)

        graph = None
        if capture:
            try:
                self.stream.begin_capture(mode=self.cp.cuda.runtime.streamCaptureModeThreadLocal)
            except self.cp.cuda.runtime.CUDARuntimeError as exc:
                # cudaErrorNotSupported or cudaErrorStreamCaptureUnsupported.
                if exc.status not in (801, 900):
                    raise
                self.time_args = (clock, 0., 0.)
            else:
                try:
                    submit(0.)
                    self.kernels["next_step"]((1,), (1,), (clock,), stream=self.stream)
                finally:
                    graph = self.stream.end_capture()

        def step(index):
            if graph is None:
                submit(sim.time + index*sim.dt)
                if nprobe:
                    self.capture(samples[index], buffer)
            else:
                graph.launch(self.stream)
                if nprobe and ((index+1) % capacity == 0 or index+1 == sim.Nt):
                    first = (index//capacity)*capacity
                    self.capture(samples[first:index+1], buffer)
        return step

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
    pml = np.int32(sim.pml is not None)
    backend = CUDA(components, nodes, int(shape_args[-1]), pml) if sim.backend == "cuda" else CPU()
    upload = backend.upload
    with backend.stream:
        try:
            u = upload(state)
            slope = backend.zeros(state.size)
            reg = backend.zeros(ncell*components*int(shape_args[-1])*(1+int(pml)))
            ref, metric, lift, speed, loss, geom, period, links = map(upload, operators)
            profile = upload(sim.pml if pml else np.zeros(1))
            memory = upload(sim._pml_memory)
            memory_slope = backend.zeros(sim._pml_memory.size)
            poles = upload(pole_state)
            pole_args = (upload(pole_offsets), upload(pole_params), poles)
            starts, sources, table, face_starts, face_sources = map(upload, source_data)
            volume_args = (u, slope, reg, ref, metric, lift, speed, loss, geom, starts, sources, table,
                           pml, profile, memory, memory_slope, *pole_args)
            face_args = (u, slope, reg, period, links, geom, pml, face_starts, face_sources)
            cells = [(p, upload(ids)) for p, ids in cell_groups]
            faces = [(p, upload(ids)) for p, ids in face_groups]
            steps = (sim.Nt + stride - 1)//stride if history else 0
            snapshots = backend.output((steps, *state.shape))
            polarization_history = None
            if steps and sim.components[0][0] == "Ez" and pole_offsets[-1]:
                polarization_history = backend.output((steps, ncell, nodes))
                p_out = backend.zeros(ncell*nodes)
            samples = backend.output((sim.Nt, len(probe_cells), components))
            final = backend.output(state.shape)
            if pole_offsets[-1]:
                final_poles = backend.output(pole_state.shape)
            if pml:
                final_memory = backend.output(sim._pml_memory.shape)
            probe_args = ()
            if len(probe_cells):
                probe_args = (m, np.int32(nodes), upload(probe_cells), upload(weights), u)
            advance_step = backend.make_step(sim, ticks, tick, shape_args, cells, faces,
                                             volume_args, face_args, probe_args, samples)
            for step in tqdm(range(sim.Nt), disable=not progress, desc="DGTD"):
                advance_step(step)
                if history and step % stride == 0:
                    backend.capture(snapshots[step//stride], u)
                    if polarization_history is not None:
                        backend.launch("polarization", ncell*nodes, np.int32(nodes), *pole_args, p_out)
                        backend.capture(polarization_history[step//stride], p_out)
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
