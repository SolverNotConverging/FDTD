/* Called once per active cell, directed face, or probe by both backends.
   m = component/face count, nodes = volume nodes, trace = nodes per face.
   State is node-major: scalar p followed by Cartesian flux components q. */
#ifdef __CUDACC__
#define DG_INLINE static __device__ __forceinline__
#else
#include <math.h>
#define DG_INLINE static inline
#endif

DG_INLINE double drive(double t, const double *s) {
    double u = (t - s[0]) / s[1];
    if (s[2] < 0.0) return exp(-u*u);
    double phase = 3.14159265358979323846 * (s[2] + s[3]) * (t - s[0]);
    if (s[2] == s[3]) {
        double ramp = fmax(0.0, (t - s[0]) * s[3]);
        return -expm1(-ramp*ramp*ramp) * sin(phase);
    }
    return sin(phase) * exp(-u*u);
}

/* Trapezoidal Debye or Lorentz constitutive relation:
   delta P = a * (E_old + E_new)/2 + b.  Drude is Lorentz with omega0=0. */
DG_INLINE void pole_increment(const double *param, const double *pj, double h,
        double *a, double *b) {
    if (param[1] == 0.0) {
        double factor = h/(param[3]+0.5*h);
        *a = factor*param[2];
        *b = -factor*pj[0];
    } else {
        double factor = h/(1.0+0.5*h*param[4]+0.25*h*h*param[3]);
        *a = factor*0.5*h*param[2];
        *b = factor*(pj[1]-0.5*h*param[3]*pj[0]);
    }
}

/* Affine elements share reference differentiation and lift matrices. Only
   the inverse Jacobian and face measures vary from element to element. */
struct CellData {
    double *u, *slope, *reg;
    const double *ref, *metric, *lift, *speed, *loss, *geom;
    const int *starts;
    const double *sources, *table;
    const double *profile;
    double *memory, *memory_slope;
    const int *pole_offsets;
    const double *pole_params;
    double *poles;
};

DG_INLINE double source_value(double time, const double *s, const double *table) {
    if (s[1] >= 0.0) return drive(time, s);
    double t = (time-s[0])/(-s[1]);
    int n = (int)s[3];
    if (t < 0.0 || t >= n) return 0.0;
    int index = (int)t;
    const double *samples = table+(int)s[2];
    double next = index+1 < n ? samples[index+1] : 0.0;
    return samples[index]+(t-index)*(next-samples[index]);
}

/* Each invocation owns one node, including its PML and constitutive state.
   All nodes read the same immutable midpoint state and integrated fluxes. */
template<int M, int N, int T, bool Commit, bool Pml>
DG_INLINE void volume_node(int cell, int v, double h, double time,
        const CellData &a, const double *state) {
    const int D = M-1;
    const int node = cell*N+v;
    const double *metric = a.metric+cell*D*D;
    const double *speed = a.speed+cell*M;
    const double *loss = a.loss+cell*M;
    double rhs[M];
    for (int j=0; j<M; ++j) rhs[j] = -loss[j]*state[v*M+j];
    // Differentiate on the reference element, then apply the affine map.
    // The scalar field's reference derivatives serve every physical axis.
    double reference_grad[D][M] = {};
    for (int r=0; r<D; ++r)
        for (int i=0; i<N; ++i) {
            double weight = a.ref[(v*N+i)*D+r];
            for (int j=0; j<M; ++j)
                reference_grad[r][j] += weight*state[i*M+j];
        }
    for (int d=0; d<D; ++d) {
        double divergence = 0.0, gradient = 0.0;
        for (int r=0; r<D; ++r) {
            divergence += metric[r*D+d]*reference_grad[r][1+d];
            gradient += metric[r*D+d]*reference_grad[r][0];
        }
        double deriv[2] = {-speed[0]*divergence, -speed[1+d]*gradient};
        if (Pml) {
            const double *profile = a.profile+(cell*D+d)*3;
            for (int k=0; k<2; ++k) {
                int idx = (node*D+d)*2+k;
                double psi = a.memory[idx] + (Commit ? 0.5*h*a.memory_slope[idx] : 0.0);
                double rate = profile[1]*deriv[k] - profile[2]*psi;
                if (Commit) a.memory[idx] += h*rate;
                else a.memory_slope[idx] = rate;
                deriv[k] = profile[0]*deriv[k]+psi;
            }
        }
        rhs[0] += deriv[0];
        rhs[1+d] += deriv[1];
    }
    for (int i=a.starts[cell]; i<a.starts[cell+1]; ++i) {
        const double *s = a.sources+i*(4+N*M);
        double amplitude = source_value(time, s, a.table);
        for (int j=0; j<M; ++j) rhs[j] += amplitude*s[4+v*M+j];
    }
    int begin = a.pole_offsets[cell], stop = a.pole_offsets[cell+1];
    double *u = a.u+node*M;
    if (!Commit) {
        for (int i=begin; i<stop; ++i) {
            const double *param = a.pole_params+6*i;
            int j = (int)param[0];
            const double *pj = a.poles+(i*N+v)*2;
            double current = param[1] == 0.0 ? (param[2]*u[j]-pj[0])/param[3] : pj[1];
            rhs[j] -= param[5]*current;
        }
        for (int j=0; j<M; ++j) a.slope[node*M+j] = rhs[j];
        return;
    }
    double next[M];
    for (int j=0; j<M; ++j) next[j] = u[j]+h*rhs[j];
    // For this upwind flux pL - p* = -ZL (qL - q*). The left
    // impedance is constant over the face and its local time interval,
    // so both corrections use one integrated normal-flux register.
    constexpr int channels = Pml ? 2 : 1;
    for (int f=0; f<M; ++f) {
        int face = cell*M+f;
        const double *geom = a.geom+face*(D+4);
        const double *flux = a.reg+face*T*channels;
        const double *lift = a.lift+(f*N+v)*T;
        double jump = 0.0, xjump = 0.0;
        for (int q=0; q<T; ++q) {
            jump += lift[q]*flux[channels*q];
            if (Pml) xjump += lift[q]*flux[channels*q+1];
        }
        jump *= geom[D+2];
        double pressure = -geom[D]*jump;
        if (Pml) xjump *= geom[D+2];
        else next[0] += speed[0]*jump;
        for (int d=0; d<D; ++d) {
            double vector = speed[1+d]*geom[d]*pressure;
            if (Pml) {
                const double *profile = a.profile+(cell*D+d)*3;
                double scalar = speed[0]*(d ? jump-xjump : xjump);
                int idx = (node*D+d)*2;
                next[0] += profile[0]*scalar;
                next[1+d] += profile[0]*vector;
                a.memory[idx] += profile[1]*scalar;
                a.memory[idx+1] += profile[1]*vector;
            } else {
                next[1+d] += vector;
            }
        }
    }
    if (begin < stop) {
        double coeff[M] = {}, bias[M] = {}, mean[M];
        for (int i=begin; i<stop; ++i) {
            const double *param = a.pole_params+6*i;
            double k, b;
            pole_increment(param, a.poles+(i*N+v)*2, h, &k, &b);
            int j = (int)param[0];
            coeff[j] += param[5]*k;
            bias[j] += param[5]*b;
        }
        for (int j=0; j<M; ++j) {
            mean[j] = (u[j]+next[j]-bias[j])/(2.0+coeff[j]);
            if (coeff[j] != 0.0) next[j] = 2.0*mean[j]-u[j];
        }
        for (int i=begin; i<stop; ++i) {
            const double *param = a.pole_params+6*i;
            double *pj = a.poles+(i*N+v)*2, k, b;
            pole_increment(param, pj, h, &k, &b);
            double increment = k*mean[(int)param[0]]+b;
            pj[0] += increment;
            if (param[1] != 0.0) pj[1] = 2.0*(increment/h)-pj[1];
        }
    }
    for (int j=0; j<M; ++j) u[j] = next[j];
}

template<int m, int nodes, int trace, bool pml>
DG_INLINE void surface(int face, int end, int span, double tick, double time,
        const double *u, const double *slope, double *reg, const int *period,
        const int *links, const double *geometry,
        const int *starts, const double *sources) {
    int dim = m-1, left = face/m;
    const int *link = links + face*(2+2*trace);
    int right = link[0], bc = link[1];
    const double *g = geometry + face*(dim+4);
    double zr = g[dim+1], h = span*tick;
    /* Distance from each predictor origin to this face interval's midpoint. */
    double tl = (((end-1)&(period[left]-1))+1-0.5*span)*tick;
    double tr = (((end-1)&(period[right]-1))+1-0.5*span)*tick;
    for (int a=0; a<trace; ++a) {
        int l = (left*nodes+link[2+a])*m, r = (right*nodes+link[2+trace+a])*m;
        double pl = u[l]+tl*slope[l], ql = 0.0;
        double pr = u[r]+tr*slope[r], qr = 0.0;
        for (int d=0; d<dim; ++d) {
            ql += g[d]*(u[l+d+1]+tl*slope[l+d+1]);
            qr += g[d]*(u[r+d+1]+tr*slope[r+d+1]);
        }
        double incident_x = 0.0;
        for (int i=starts[face]; i<starts[face+1]; ++i) {
            const double *s = sources+8*i;
            if ((int)s[7] != a) continue;
            double pulse = drive(time, s);
            pr += s[4]*pulse;
            qr += s[5]*pulse;
            incident_x += s[6]*pulse;
        }
        /* Ghost traces: scalar-odd wall, normal-flux-odd wall, incoming-zero. */
        if (bc == 1) { pr = -pl; qr = ql; }
        if (bc == 2) { pr = pl; qr = -ql; }
        if (bc == 3) { pr = 0.0; qr = 0.0; }
        double dp = pl-pr, dq = ql-qr;
        double *out = reg + (face*trace+a)*(1+pml);
        double qjump = (zr*dq-dp)*g[dim+3];
        out[0] += h*qjump;       /* qL - q* */
        if (pml) {
            /* Average the tangential q trace and upwind its normal trace.
               Split n.(qL-q*) by Cartesian derivative for the PML memories. */
            double qxjump = (u[l+1]+tl*slope[l+1]) - (u[r+1]+tr*slope[r+1])-incident_x;
            double tangent = bc ? 0.0 : 0.5*(qxjump-g[0]*dq);
            out[1] += h*g[0]*(tangent+g[0]*qjump);
        }
    }
}

DG_INLINE void scalar_polarization(int node, int m, const int *offsets,
        const double *params, const double *poles, double *out) {
    int cell = node/m;
    double value = 0.0;
    for (int i=offsets[cell]; i<offsets[cell+1]; ++i)
        if ((int)params[6*i] == 0) value += poles[(i*m+node%m)*2];
    out[node] = value;
}

DG_INLINE void sample(int probe, int m, int nodes, const int *cells, const double *weights,
        const double *u, double *out) {
    for (int j=0; j<m; ++j) {
        double value = 0.0;
        for (int v=0; v<nodes; ++v)
            value += weights[probe*nodes+v]*u[(cells[probe]*nodes+v)*m+j];
        out[probe*m+j] = value;
    }
}
