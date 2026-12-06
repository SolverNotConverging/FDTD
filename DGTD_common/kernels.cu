extern "C" __global__ void cells(int n, const int *ids, int m, int nodes, int trace, int commit,
        double h, double time, double *u, double *slope, double *reg,
        const double *grad, const double *speed, const double *loss,
        const double *geom, const int *starts, const double *sources, const double *table, int pml,
        const double *profile, double *memory, double *memory_slope,
        const int *pole_offsets, const double *pole_params, double *poles) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) volume(ids[i], m, nodes, trace, commit, h, time, u, slope, reg, grad, speed,
                      loss, geom, starts, sources, table, pml, profile, memory, memory_slope,
                      pole_offsets, pole_params, poles);
}

extern "C" __global__ void faces(int n, const int *ids, int m, int nodes, int trace, int end,
        int span, double tick, double time, const double *u, const double *slope, double *reg,
        const int *period, const int *links, const double *geom, int pml,
        const int *starts, const double *sources) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) surface(ids[i], m, nodes, trace, end, span, tick, time, u, slope, reg, period, links, geom, pml,
                       starts, sources);
}

extern "C" __global__ void polarization(int n, int m, const int *offsets,
        const double *params, const double *poles, double *out) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) scalar_polarization(i, m, offsets, params, poles, out);
}

extern "C" __global__ void probes(int n, int m, int nodes, const int *ids,
        const double *weights, const double *u, double *out) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) sample(i, m, nodes, ids, weights, u, out);
}
