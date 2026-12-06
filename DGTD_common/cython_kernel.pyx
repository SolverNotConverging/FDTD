# cython: boundscheck=False, wraparound=False, initializedcheck=False
"""Batch the shared DG operators over the active elements of an LTS tier."""
cdef extern from "maxwell.h" nogil:
    void volume(int, int, int, int, int, double, double, double*, double*, double*,
                const double*, const double*, const double*, const double*,
                const int*, const double*, const double*, int, const double*, double*, double*,
                const int*, const double*, double*)
    void surface(int, int, int, int, int, int, double, double, const double*, const double*,
                 double*, const int*, const int*, const double*, int, const int*, const double*)
    void scalar_polarization(int, int, const int*, const double*, const double*, double*)
    void sample(int, int, int, const int*, const double*, const double*, double*)


def cells(const int[::1] ids, int m, int nodes, int trace, int commit, double h, double time,
          double[::1] u, double[::1] slope, double[::1] reg,
          const double[::1] grad, const double[::1] speed, const double[::1] loss,
          const double[::1] geom, const int[::1] starts, const double[::1] sources,
          const double[::1] table, int pml, const double[::1] profile, double[::1] memory, double[::1] memory_slope,
          const int[::1] pole_offsets, const double[::1] pole_params, double[::1] poles):
    cdef Py_ssize_t i
    with nogil:
        for i in range(ids.shape[0]):
            volume(ids[i], m, nodes, trace, commit, h, time, &u[0], &slope[0], &reg[0], &grad[0],
                   &speed[0], &loss[0], &geom[0], &starts[0], &sources[0], &table[0], pml, &profile[0], &memory[0], &memory_slope[0],
                   &pole_offsets[0], &pole_params[0], &poles[0])


def faces(const int[::1] ids, int m, int nodes, int trace, int end, int span, double tick, double time,
          const double[::1] u, const double[::1] slope, double[::1] reg,
          const int[::1] period, const int[::1] links, const double[::1] geom, int pml,
          const int[::1] starts, const double[::1] sources):
    cdef Py_ssize_t i
    with nogil:
        for i in range(ids.shape[0]):
            surface(ids[i], m, nodes, trace, end, span, tick, time, &u[0], &slope[0], &reg[0],
                    &period[0], &links[0], &geom[0], pml, &starts[0], &sources[0])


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
