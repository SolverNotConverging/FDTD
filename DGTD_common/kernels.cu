template<bool Commit>
__global__ void cells(int n, const int *ids,
        double h, double time, double *u, double *slope, double *reg,
        const double *ref, const double *metric, const double *lift,
        const double *speed, const double *loss,
        const double *geom, const int *starts, const double *sources, const double *table, int pml,
        const double *profile, double *memory, double *memory_slope,
        const int *pole_offsets, const double *pole_params, double *poles, const int *step, double origin, double dt) {
    // A power-of-two group owns a cell, one lane per volume node. The
    // remaining lanes help load the state and clear the integrated flux.
    constexpr int N = DG_NODES, M = DG_COMPONENTS, T = DG_TRACE;
    constexpr int width = N <= 2 ? 2 : N <= 4 ? 4 : N <= 8 ? 8 : 16;
    constexpr int block_size = 128;
    int group = threadIdx.x / width, lane = threadIdx.x % width;
    int i = blockIdx.x*(block_size/width)+group;
    if (i >= n) return;
    unsigned mask = ((1u << width)-1) << ((threadIdx.x % 32) - lane);
    int cell = ids[i], base = cell*N*M;
    __shared__ double states[block_size/width][N*M];
    double *state = states[group];
    for (int j=lane; j<N*M; j+=width)
        state[j] = u[base+j]+(Commit ? 0.5*h*slope[base+j] : 0.0);
    __syncwarp(mask);
    time += __dadd_rn(origin, __dmul_rn(*step, dt));
    CellData data = {u, slope, reg, ref, metric, lift, speed, loss, geom, starts, sources,
                     table, profile, memory, memory_slope, pole_offsets, pole_params, poles};
    if (Commit) {
        if (lane < N) volume_node<M,N,T,true,DG_PML>(cell,lane,h,time,data,state);
        __syncwarp(mask);
        for (int j=lane; j<M*T*(1+DG_PML); j+=width) reg[cell*M*T*(1+DG_PML)+j] = 0.0;
    } else if (lane < N) {
        volume_node<M,N,T,false,DG_PML>(cell,lane,h,time,data,state);
    }
}

extern "C" __global__ void faces(int n, const int *ids, int end,
        int span, double tick, double time, const double *u, const double *slope, double *reg,
        const int *period, const int *links, const double *geom, int pml,
        const int *starts, const double *sources, const int *step, double origin, double dt) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    time += __dadd_rn(origin, __dmul_rn(*step, dt));
    if (i < n)
        surface<DG_COMPONENTS,DG_NODES,DG_TRACE,DG_PML>(ids[i], end, span, tick, time,
            u, slope, reg, period, links, geom, starts, sources);
}

extern "C" __global__ void polarization(int n, int m, const int *offsets,
        const double *params, const double *poles, double *out) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) scalar_polarization(i, m, offsets, params, poles, out);
}

extern "C" __global__ void probes(int n, int m, int nodes, const int *ids,
        const double *weights, const double *u, double *out, const int *step, int capacity) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) sample(i, m, nodes, ids, weights, u, out + (size_t)(*step % capacity)*n*m);
}
extern "C" __global__ void next_step(int *step) {
    ++*step;
}
