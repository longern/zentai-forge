// Energy for a second, independent flat-lay comparison. Millimetres, mN.
// A triangle's warp, weft, diagonal and shear terms are the same ones
// used for standing. The orientation barrier acts in the table projection.
// Same-side triangles also have a discrete bending energy. Actual creases
// at the common rim are free hinges. No silhouette or paint inputs here.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lay {
struct P {
  double x, y, z;
  P operator+(P a) const { return {x + a.x, y + a.y, z + a.z}; }
  P operator-(P a) const { return {x - a.x, y - a.y, z - a.z}; }
  P operator*(double w) const { return {w * x, w * y, w * z}; }
  double dot(P a) const { return x * a.x + y * a.y + z * a.z; }
  P cross(P a) const {
    return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x};
  }
  double length() const { return std::sqrt(dot(*this)); }
};
struct Face {
  P u{}, v{}, normal{}, du{}, dv{}, dn{};
  double inverse = 0;
};
constexpr double inf = std::numeric_limits<double>::infinity();

double energy(int count, const int *t, const double *derivative,
              const double *area, const double *side, const P *x, P *grad,
              double kx, double ky, int edges, const int *hinge,
              const double *stiffness, double *metrics) {
  std::vector<Face> f(count);
  double elastic = 0., bending = 0., penalty = 0.;
  for (int i = 0; i < count; i++) {
    Face &a = f[i];
    const int *ix = t + 3 * i;
    const double *g = derivative + 6 * i;
    // Subtract a common origin first. Subdivision can generate quite
    // thin triangles far from the coordinate origin.
    for (int j = 1; j < 3; j++) {
      P delta = x[ix[j]] - x[ix[0]];
      a.u = a.u + delta * g[2 * j];
      a.v = a.v + delta * g[2 * j + 1];
    }
    auto normal = a.u.cross(a.v);
    // A null side selects a 3D shell, free to turn. The area
    // penalty then prevents collapse in the element's own plane.
    double J = side ? side[i] * normal.z : normal.length();
    if (!(J > 1.e-10))
      return inf;
    a.inverse = 1. / normal.length();
    a.normal = normal * a.inverse;
    auto fibre = [&](double s, double p, double k) {
      P d = a.u * s + a.v * p;
      double r = d.length();
      if (r < 1.)
        k *= .035;
      k *= area[i];
      P force = d * (k * (r - 1.) / r);
      a.du = a.du + force * s;
      a.dv = a.dv + force * p;
      elastic += .5 * k * (r - 1.) * (r - 1.);
    };
    fibre(1., 0., kx);
    fibre(0., 1., ky);
    constexpr double q = .7071067811865475244;
    fibre(q, q, .08 * std::min(kx, ky));
    fibre(q, -q, .08 * std::min(kx, ky));
    double shear = a.u.dot(a.v), k = area[i] * 25. / 290. * ky;
    elastic += .5 * k * shear * shear;
    a.du = a.du + a.v * (k * shear);
    a.dv = a.dv + a.u * (k * shear);

    double dj = 0.;
    if (J < .28) {
      double gap = J - .28;
      penalty += .5 * area[i] * 750. * gap * gap;
      dj += area[i] * 750. * gap;
    }
    // Log barrier for strict injectivity in the top view.
    if (J < .10) {
      double delta = .10 - J, logarithm = std::log(J / .10);
      double coeff = area[i] * 650.;
      penalty -= coeff * delta * delta * logarithm;
      dj += coeff * delta * (2. * logarithm - delta / J);
    }
    P vertical = side ? P{0., 0., side[i] * dj} : a.normal * dj;
    a.du = a.du + a.v.cross(vertical);
    a.dv = a.dv + vertical.cross(a.u);
  }
  for (int i = 0; i < edges; i++) {
    Face &a = f[hinge[2 * i]];
    Face &b = f[hinge[2 * i + 1]];
    P d = a.normal - b.normal;
    // A completely free shell can otherwise fold back onto the
    // neighbouring triangle, whose shared edge precludes a positive
    // pairwise contact distance. Use 2 k tan²(theta/2), with the
    // same small-angle response. A prescribed table rim is distinct.
    double denom = side ? 1. : 1. - .25 * d.dot(d);
    if (!(denom > 1.e-10))
      return inf;
    bending += .5 * stiffness[i] * d.dot(d) / denom;
    P moment = d * (stiffness[i] / (denom * denom));
    a.dn = a.dn + moment;
    b.dn = b.dn - moment;
  }
  for (int i = 0; i < count; i++) {
    const auto &a = f[i];
    P e = (a.dn - a.normal * a.normal.dot(a.dn)) * a.inverse;
    P u = a.du + a.v.cross(e);
    P v = a.dv + e.cross(a.u);
    for (int j = 0; j < 3; j++) {
      int idx = t[3 * i + j];
      grad[idx] = grad[idx] + u * derivative[6 * i + 2 * j] +
                  v * derivative[6 * i + 2 * j + 1];
    }
  }
  metrics[0] = elastic;
  metrics[1] = bending;
  metrics[2] = penalty;
  return elastic + bending + penalty;
}
} // namespace lay

extern "C" double onTable(int n, const int *t, const double *g, const double *a,
                          const double *s, const double *x, double *grad,
                          double kx, double ky, int m, const int *pairs,
                          const double *k, double *metrics) {
  using namespace lay;
  static_assert(sizeof(P) == 3 * sizeof(double), "unexpected vertex packing");
  return energy(n, t, g, a, s, reinterpret_cast<const P *>(x),
                reinterpret_cast<P *>(grad), kx, ky, m, pairs, k, metrics);
}
