#pragma once
#include "maxwell.h"
#ifdef _OPENMP
#include <omp.h>
#endif
static inline int team_size(int workers) {
#ifdef _OPENMP
    int limit = omp_get_max_threads();
    return workers < limit ? workers : limit;
#else
    return 1;
#endif
}

struct CpuData {
    CellData cell;
    const int *period, *links, *face_starts;
    const double *face_sources;
};

// All three stages operate on independent contiguous slices of a tier.
typedef void (*Batch)(const int *, int, int, int, double, double, const CpuData &);
struct CpuKernels {
    Batch predict, faces, commit;
};

template<int M, int N, int T, bool Commit, bool Pml>
static void volume_batch(const int *ids, int count, int end, int span, double tick, double time,
        const CpuData &data) {
    const CellData &a = data.cell;
    double h = span*tick;
    for (int i=0; i<count; ++i) {
        int cell = ids[i], base = cell*N*M;
        double state[N*M];
        for (int j=0; j<N*M; ++j)
            state[j] = a.u[base+j]+(Commit ? 0.5*h*a.slope[base+j] : 0.0);
        for (int v=0; v<N; ++v) volume_node<M,N,T,Commit,Pml>(cell,v,h,time,a,state);
        if (Commit)
            for (int j=0; j<M*T*(1+Pml); ++j) a.reg[cell*M*T*(1+Pml)+j] = 0.0;
    }
}

template<int M, int N, int T, bool Pml>
static void face_batch(const int *ids, int count, int end, int span, double tick, double time,
        const CpuData &data) {
    const CellData &a = data.cell;
    for (int i=0; i<count; ++i)
        surface<M,N,T,Pml>(ids[i], end, span, tick, time, a.u, a.slope, a.reg,
                           data.period, data.links, a.geom, data.face_starts, data.face_sources);
}

template<int M, int N, int T, bool Pml>
static CpuKernels kernels() {
    return {volume_batch<M,N,T,false,Pml>, face_batch<M,N,T,Pml>, volume_batch<M,N,T,true,Pml>};
}

template<int M, int N, int T>
static CpuKernels kernels_for(bool pml) {
    return pml ? kernels<M,N,T,true>() : kernels<M,N,T,false>();
}

static inline CpuKernels select_kernels(int m, int n, bool pml) {
    if (m == 2) {
        switch (n) {
            case 2: return kernels_for<2,2,1>(pml);
            case 3: return kernels_for<2,3,1>(pml);
            case 4: return kernels_for<2,4,1>(pml);
            case 5: return kernels_for<2,5,1>(pml);
        }
    } else if (m == 3) {
        switch (n) {
            case 3: return kernels_for<3,3,2>(pml);
            case 6: return kernels_for<3,6,3>(pml);
            case 10: return kernels_for<3,10,4>(pml);
            case 15: return kernels_for<3,15,5>(pml);
        }
    }
    return {};
}
