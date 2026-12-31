// Initial joint paper/surface fit. The application never loads this module.
// Negative orientation in the sheet, positive Jacobian against the sewn
// reference normal. No deformation from this prediction is exported as cloth.
#include <algorithm>
#include <cmath>
#include <limits>

double dot3(const double* a, const double* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
void cross3(const double* a, const double* b, double* u) {
    for (int i = 0; i < 3; ++i)
        u[i] = a[(i+1)%3]*b[(i+2)%3] - a[(i+2)%3]*b[(i+1)%3];
}

// All coordinates in mm. dq and dx are zeroed by the caller and accumulated
// at two different sets of indices. Multiple paper nodes can share a sewn node.
extern "C" double energy(int count, const int* paper, const int* sewn,
                         const double* areas, const double* normals, const double* q,
                         const double* x, double* dq, double* dx, double* stats,
                         double stretchGoal, double peak, double strength) {
    using std::max;
    using std::min;
    double value = 0.;
    for (int k = 0; k < count; ++k) {
        const int* p = paper + 3*k;
        const int* t = sewn + 3*k;
        const double* n = normals + 3*k;
        const double a = areas[k];
        const double ex = q[2*p[1]] - q[2*p[0]], ey = q[2*p[1]+1] - q[2*p[0]+1];
        const double fx = q[2*p[2]] - q[2*p[0]], fy = q[2*p[2]+1] - q[2*p[0]+1];
        const double det = ex*fy - ey*fx;
        if (!(det < -.10*a)) return std::numeric_limits<double>::infinity();
        const double gx[3] = {(ey-fy)/det, fy/det, -ey/det};
        const double gy[3] = {(fx-ex)/det, -fx/det, ex/det};

        // Columns of F = [x1-x0, x2-x0] [q1-q0, q2-q0]^-1 and eigenvalues of F'F.
        double u[3], v[3];
        for (int j = 0; j < 3; ++j) {
            double y = x[3*t[1]+j] - x[3*t[0]+j], z = x[3*t[2]+j] - x[3*t[0]+j];
            u[j] = gx[1]*y + gx[2]*z;
            v[j] = gy[1]*y + gy[2]*z;
        }
        double d = dot3(u,u), e = dot3(u,v), f = dot3(v,v);
        double half = .5*(d+f), gap = .5*(d-f);
        double h = std::sqrt(gap*gap + e*e + 1.e-12);
        double U = std::sqrt(half+h), V = std::sqrt(max(1.e-10,half-h));
        double c[3], cv[3], cu[3];
        cross3(u,v,c);
        cross3(v,n,cv);
        cross3(n,u,cu);
        double J = dot3(c,n);
        if (!(J > .012)) return std::numeric_limits<double>::infinity();
        double hi = max(U-stretchGoal,0.), lo = min(V-.76,0.);
        double turn = min(J-.46,0.);
        const double ar = -det/(2.*a), shrink = min(0.,ar-.58);
        double eu = U-1.13, ev = V-1.016;
        double base = strength*(eu*eu + .54*ev*ev);
        value += .5*a*(base + peak*hi*hi + 6.*lo*lo + 15.*turn*turn + 22.*shrink*shrink);
        stats[0] = max(stats[0],U);
        stats[1] = min(stats[1],V);
        stats[2] = min(stats[2],J);

        // Differentiate with respect to both configurations, including the
        // changing rest triangle. Quadrature weights use the fixed source area.
        double a0 = (strength*eu + peak*hi)/U, a1 = (strength*.54*ev + 6.*lo)/V;
        double b = .5*(a0+a1), b2 = .5*(a0-a1)/h;
        for (int j = 0; j < 3; ++j) {
            double s = a*(u[j]*(b+b2*gap) + v[j]*b2*e + 15.*turn*cv[j]);
            double r = a*(v[j]*(b-b2*gap) + u[j]*b2*e + 15.*turn*cu[j]);
            for (int z = 0; z < 3; ++z) {
                double du = s*gx[z] + r*gy[z];
                dx[3*t[z]+j] += du;
                dq[2*p[z]] -= du*u[j];
                dq[2*p[z]+1] -= du*v[j];
            }
        }
        for (int z = 0; z < 3; ++z) {
            double r = a*22.*shrink*ar;
            dq[2*p[z]] += r*gx[z];
            dq[2*p[z]+1] += r*gy[z];
        }
    }
    return value;
}
