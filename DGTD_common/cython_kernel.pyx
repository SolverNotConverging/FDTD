# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""Batch the shared DG operators over the active elements of an LTS tier."""
from cython.parallel cimport prange
from libcpp.vector cimport vector

cdef extern from "cpu.h" nogil:
    int team_size(int)
    cdef struct CellData:
        double *u
        double *slope
        double *reg
        const double *ref
        const double *metric
        const double *lift
        const double *speed
        const double *loss
        const double *geom
        const int *starts
        const double *sources
        const double *table
        const double *profile
        double *memory
        double *memory_slope
        const int *pole_offsets
        const double *pole_params
        double *poles
    cdef struct CpuData:
        CellData cell
        const int *period
        const int *links
        const int *face_starts
        const double *face_sources

    ctypedef void (*Batch)(const int*, int, int, int, double, double, const CpuData&) noexcept nogil
    cdef struct CpuKernels:
        Batch predict
        Batch faces
        Batch commit
    CpuKernels select_kernels(int, int, bint)
    void scalar_polarization(int, int, const int*, const double*, const double*, double*)
    void sample(int, int, int, const int*, const double*, const double*, double*)


cdef struct Tier:
    const int *ids
    int count
    int period
    int workers


cdef void run_batch(Batch batch, const Tier &tier, int end, double tick, double time,
                    const CpuData &data) noexcept nogil:
    cdef int i, begin, stop
    if tier.workers == 1:
        batch(tier.ids, tier.count, end, tier.period, tick, time, data)
    else:
        for i in prange(tier.workers, num_threads=tier.workers, schedule="static"):
            begin = <int>((<long long>tier.count*i)//tier.workers)
            stop = <int>((<long long>tier.count*(i+1))//tier.workers)
            batch(tier.ids+begin, stop-begin, end, tier.period, tick, time, data)


cdef class Stepper:
    """Bind contiguous buffers and select order-specific operators once per run."""
    cdef CpuData data
    cdef CpuKernels kernels
    cdef vector[Tier] cells, faces
    cdef int ticks
    cdef double tick
    cdef tuple buffers
    cdef list tier_buffers

    def __init__(self, int ticks, double tick, int m, int nodes, int trace, cells, faces,
                 double[::1] u, double[::1] slope, double[::1] reg,
                 const double[::1] ref, const double[::1] metric, const double[::1] lift,
                 const double[::1] speed, const double[::1] loss, const double[::1] geom,
                 const int[::1] starts, const double[::1] sources, const double[::1] table,
                 int pml, const double[::1] profile, double[::1] memory, double[::1] memory_slope,
                 const int[::1] pole_offsets, const double[::1] pole_params, double[::1] poles,
                 const int[::1] period, const int[::1] links, const int[::1] face_starts,
                 const double[::1] face_sources):
        self.tick = tick
        self.ticks = ticks
        self.kernels = select_kernels(m, nodes, pml)
        if self.kernels.predict == NULL:
            raise ValueError("Unsupported DG element shape")
        self.buffers = (u, slope, reg, ref, metric, lift, speed, loss, geom, starts, sources,
                        table, profile, memory, memory_slope, pole_offsets, pole_params, poles,
                        period, links, face_starts, face_sources)
        self.data.cell = [&u[0], &slope[0], &reg[0], &ref[0], &metric[0], &lift[0], &speed[0],
                          &loss[0], &geom[0], &starts[0], &sources[0], &table[0], &profile[0],
                          &memory[0], &memory_slope[0], &pole_offsets[0], &pole_params[0], &poles[0]]
        self.data.period = &period[0]
        self.data.links = &links[0]
        self.data.face_starts = &face_starts[0]
        self.data.face_sources = &face_sources[0]
        self.tier_buffers = []
        cdef const int[::1] ids
        cdef int p, count, workers
        cdef Tier tier
        for p, ids in cells:
            count = ids.shape[0]
            workers = team_size(max(1, min(count//256, count*<long long>nodes*nodes//60000)))
            tier = [&ids[0], count, p, workers]
            self.cells.push_back(tier)
            self.tier_buffers.append(ids)
        for p, ids in faces:
            count = ids.shape[0]
            workers = team_size(max(1, count*<long long>trace//8000))
            tier = [&ids[0], count, p, workers]
            self.faces.push_back(tier)
            self.tier_buffers.append(ids)

    def advance(self, double start):
        cdef int k, end, p
        cdef size_t i
        with nogil:
            for k in range(self.ticks):
                end = k+1
                for i in range(self.cells.size()):
                    p = self.cells[i].period
                    if (k & (p-1)) == 0:
                        run_batch(self.kernels.predict, self.cells[i], end, self.tick,
                                  start+k*self.tick, self.data)
                for i in range(self.faces.size()):
                    p = self.faces[i].period
                    if (end & (p-1)) == 0:
                        run_batch(self.kernels.faces, self.faces[i], end, self.tick,
                                  start+(end-0.5*p)*self.tick, self.data)
                for i in range(self.cells.size()):
                    p = self.cells[i].period
                    if (end & (p-1)) == 0:
                        run_batch(self.kernels.commit, self.cells[i], end, self.tick,
                                  start+(end-0.5*p)*self.tick, self.data)


def polarization(int m, const int[::1] offsets, const double[::1] params,
                 const double[::1] poles, double[::1] out):
    cdef Py_ssize_t i
    with nogil:
        for i in range(out.shape[0]):
            scalar_polarization(i, m, &offsets[0], &params[0], &poles[0], &out[0])


def probes(int m, int nodes, const int[::1] ids, const double[::1] weights,
           const double[::1] u, double[::1] out):
    cdef Py_ssize_t i
    with nogil:
        for i in range(ids.shape[0]):
            sample(i, m, nodes, &ids[0], &weights[0], &u[0], &out[0])
