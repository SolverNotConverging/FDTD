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

DG_INLINE void volume(int cell, int m, int nodes, int trace, int commit, double h, double time,
        double *u, double *slope, double *reg, const double *grad,
        const double *speed, const double *loss, const double *face_geom,
        const int *starts, const double *sources, const double *table, int pml, const double *profile,
        double *memory, double *memory_slope, const int *pole_offsets,
        const double *pole_params, double *poles) {
    int dim = m-1, dofs = nodes*m;
    u += cell*dofs;
    slope += cell*dofs;
    speed += cell*m;
    loss += cell*m;
    grad += cell*nodes*nodes*dim;
    /* P4 triangles have at most 15 nodes and 3 components. */
    double state[45], rhs[45];
    if (pml) {
        profile += cell*dim*3;
        memory += cell*nodes*dim*2;
        memory_slope += cell*nodes*dim*2;
    }
    for (int j=0; j<dofs; ++j)
        state[j] = commit ? u[j] + 0.5*h*slope[j] : u[j];
    for (int j=0; j<dofs; ++j)
        rhs[j] = -loss[j%m]*state[j];
    for (int v=0; v<nodes; ++v)
        for (int d=0; d<dim; ++d) {
            double divergence = 0.0, gradient = 0.0;
            for (int i=0; i<nodes; ++i) {
                double D = grad[(v*nodes+i)*dim+d];
                divergence += D*state[i*m+1+d];
                gradient += D*state[i*m];
            }
            for (int k=0; k<2; ++k) {
                int j = v*m + (k ? 1+d : 0);
                double derivative = k ? -speed[1+d]*gradient : -speed[0]*divergence;
                if (pml) {
                    int a = (v*dim+d)*2+k;
                    double psi = memory[a] + (commit ? 0.5*h*memory_slope[a] : 0.0);
                    double rate = profile[3*d+1]*derivative - profile[3*d+2]*psi;
                    if (commit) memory[a] += h*rate;
                    else memory_slope[a] = rate;
                    derivative = profile[3*d]*derivative + psi;
                }
                rhs[j] += derivative;
            }
        }
    for (int i=starts[cell]; i<starts[cell+1]; ++i) {
        const double *s = sources + i*(4+dofs);
        double amplitude;
        if (s[1] < 0.0) {
            double t = (time-s[0])/(-s[1]);
            int n = (int)s[3];
            if (t < 0.0 || t >= n) continue;
            int index = (int)t;
            const double *samples = table+(int)s[2];
            double next = index+1 < n ? samples[index+1] : 0.0;
            amplitude = samples[index]+(t-index)*(next-samples[index]);
        } else {
            amplitude = drive(time, s);
        }
        for (int j=0; j<dofs; ++j) rhs[j] += amplitude*s[4+j];
    }
    int begin = pole_offsets[cell], stop = pole_offsets[cell+1];
    if (!commit) {
        for (int i=begin; i<stop; ++i) {
            const double *param = pole_params+6*i;
            int component = (int)param[0];
            for (int v=0; v<nodes; ++v) {
                int j = v*m+component;
                const double *pj = poles+(i*nodes+v)*2;
                double current = param[1] == 0.0 ? (param[2]*u[j]-pj[0])/param[3] : pj[1];
                rhs[j] -= param[5]*current;
            }
        }
        for (int j=0; j<dofs; ++j) slope[j] = rhs[j];
        return;
    }
    double old[45];
    if (begin < stop) for (int j=0; j<dofs; ++j) old[j] = u[j];
    for (int j=0; j<dofs; ++j) u[j] += h*rhs[j];
    for (int f=0; f<m; ++f) {
        int face = cell*m+f;
        const double *geom = face_geom + face*(dim+2+nodes*trace);
        double *flux = reg + face*trace*3;
        for (int v=0; v<nodes; ++v)
            for (int a=0; a<trace; ++a) {
                double lift = geom[dim+2+v*trace+a];
                if (!pml) {
                    u[v*m] += speed[0]*lift*flux[3*a];
                    for (int d=0; d<dim; ++d)
                        u[v*m+1+d] += speed[1+d]*geom[d]*lift*flux[3*a+1];
                } else {
                    for (int d=0; d<dim; ++d) {
                        double scalar = speed[0]*lift*(d ? flux[3*a]-flux[3*a+2] : flux[3*a+2]);
                        double vector = speed[1+d]*geom[d]*lift*flux[3*a+1];
                        u[v*m] += profile[3*d]*scalar;
                        u[v*m+1+d] += profile[3*d]*vector;
                        memory[(v*dim+d)*2] += profile[3*d+1]*scalar;
                        memory[(v*dim+d)*2+1] += profile[3*d+1]*vector;
                    }
                }
            }
        for (int j=0; j<trace*3; ++j) flux[j] = 0.0;
    }
    if (begin < stop) {
        double coeff[3] = {0.0}, bias[45] = {0.0}, mean[45];
        for (int i=begin; i<stop; ++i) {
            const double *param = pole_params+6*i;
            int comp = (int)param[0];
            double a, b;
            for (int v=0; v<nodes; ++v) {
                pole_increment(param, poles+(i*nodes+v)*2, h, &a, &b);
                bias[v*m+comp] += param[5]*b;
            }
            coeff[comp] += param[5]*a;
        }
        for (int j=0; j<dofs; ++j) {
            mean[j] = (old[j]+u[j]-bias[j])/(2.0+coeff[j%m]);
            if (coeff[j%m] != 0.0) u[j] = 2.0*mean[j]-old[j];
        }
        for (int i=begin; i<stop; ++i) {
            const double *param = pole_params+6*i;
            for (int v=0; v<nodes; ++v) {
                double *pj = poles+(i*nodes+v)*2, a, b;
                pole_increment(param, pj, h, &a, &b);
                double increment = a*mean[v*m+(int)param[0]]+b;
                pj[0] += increment;
                if (param[1] != 0.0) pj[1] = 2.0*(increment/h)-pj[1];
            }
        }
    }
}

DG_INLINE void surface(int face, int m, int nodes, int trace, int end, int span, double tick, double time,
        const double *u, const double *slope, double *reg, const int *period,
        const int *links, const double *geometry, int pml,
        const int *starts, const double *sources) {
    int dim = m-1, left = face/m;
    const int *link = links + face*(2+2*trace);
    int right = link[0], bc = link[1];
    const double *g = geometry + face*(dim+2+nodes*trace);
    double zl = g[dim], zr = g[dim+1], h = span*tick;
    /* Distance from each predictor origin to this face interval's midpoint. */
    double tl = (((end-1)%period[left])+1-0.5*span)*tick;
    double tr = (((end-1)%period[right])+1-0.5*span)*tick;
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
        double *out = reg + (face*trace+a)*3;
        double qjump = (zr*dq-dp)/(zl+zr);
        out[0] += h*qjump;       /* qL - q* */
        out[1] += h*zl*(dp-zr*dq)/(zl+zr);    /* pL - p* */
        if (pml) {
            /* Average the tangential q trace and upwind its normal trace.
               Split n.(qL-q*) by Cartesian derivative for the PML memories. */
            double qxjump = (u[l+1]+tl*slope[l+1]) - (u[r+1]+tr*slope[r+1])-incident_x;
            double tangent = bc ? 0.0 : 0.5*(qxjump-g[0]*dq);
            out[2] += h*g[0]*(tangent+g[0]*qjump);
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
