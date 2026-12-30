#include "contact.cpp"
// Orthotropic trial material, k [N/m]. All forces in mN, lengths in mm.
inline V fiber(V d, double k, double c) {
  double l = max(d.length(), 1e-9);
  return d * (k * (l > 1 ? 1. : c) * (1. - 1. / l));
}
static void forces(int nf, F *t, V *x, V *g, double *rest, V *normal, double *opt) {
  const auto kx = opt[0], ky = opt[1], bias = .08 * min(kx, ky), low = opt[2], corner = opt[3],
             fold = opt[4], shear = opt[5];
  for (int i = 0; i < nf; i++) {
    const F a = t[i];
    auto m = rest + i * 5;
    auto e = x[a[1]] - x[a[0]], f = x[a[2]] - x[a[0]];
    V u = e * m[0] + f * m[2], v = e * m[1] + f * m[3];
    auto p = fiber(u, kx, low), q = fiber(v, ky, low);
    auto s = fiber((u + v) * M_SQRT1_2, bias, low) * M_SQRT1_2;
    auto d = fiber((u - v) * M_SQRT1_2, bias, low) * M_SQRT1_2;
    p += s + d;
    q += s - d;
    double tangent = shear * u.dot(v);
    p += v * tangent;
    q += u * tangent;
    auto n = normal[i];
    double det = u.cross(v).dot(n);
    double boost = fold * min(det - corner, 0.);
    p += v.cross(n) * boost;
    q += n.cross(u) * boost;
    auto A = (p * m[0] + q * m[1]) * m[4], B = (p * m[2] + q * m[3]) * m[4];
    g[a[0]] -= A + B;
    g[a[1]] += A;
    g[a[2]] += B;
  }
}
extern "C" void trial(int nf, F *t, int nv, int np, int *pairs, double *w, V *x, V *y, V *normal,
                      double *rest, V *fn, double *diag, double *areas, double *opt, int iters, V *prev,
                      V *raw, int *cols, double *planes) {
  vector<V> old(nv), g(nv);
  double kt = opt[6], kn = opt[7], m = opt[8], momentum = opt[9];
  copy(x, x + nv, old.data());
  for (int j = 0; j < iters; j++) {
    if (j == iters - 64)
      copy(x, x + nv, prev);
    fill(g.begin(), g.end(), V{});
    forces(nf, t, x, g.data(), rest, fn, opt);
    for (int i = 0; i < np; i++) {
      int a = pairs[2 * i], b = pairs[2 * i + 1];
      V D = (x[a] - x[b]) * w[i];
      g[a] += D;
      g[b] -= D;
    }
    for (int i = 0; i < nv; i++) {
      auto n = normal[i], r = x[i] - y[i];
      double depth = r.dot(n);
      if (j == iters - 1)
        raw[i] = g[i];
      V corr = r * kt + n * (max(0., depth) * (kn - kt));
      V v = (x[i] - old[i]) * momentum - (g[i] + corr * areas[i]) * (m / diag[i]);
      old[i] = x[i];
      auto delta = r + v;
      delta -= n * min(0., delta.dot(n));
      if (cols[i + 1] > cols[i]) {
        for (int its = 0; its < 6; its++) {
          double worst = 0.;
          for (int k = cols[i]; k < cols[i + 1]; k++) {
            auto support = planes + 4 * k;
            V dir = {support[0], support[1], support[2]};
            double r = support[3] - delta.dot(dir);
            if (r > 0) {
              delta += dir * r;
              worst = max(worst, r);
            }
          }
          if (worst < 1.e-6)
            break;
          delta -= n * min(0., delta.dot(n));
        }
      }
      x[i] = y[i] + delta;
    }
  }
}
