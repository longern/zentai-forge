// First optimize the distortion and log area of the spherical map.
// Then minimize the two-surface attachment error in physical units.
#include "vectors.hpp"
extern "C" double obj(const P* delta, const P* u0, const double* s, P* u, P* g, int n, int f,
                      const int* t, const double* goal, const P* coeff, const double* weight,
                      double kappa) {
  double E = 0.;
  for (int i = 0; i < n; i++) {
    u[i] = unit(u0[i] + delta[i] * s[i]);
    g[i] = {};
  }
  for (int i = 0; i < f; i++) {
    int a = t[3 * i], b = t[3 * i + 1], c = t[3 * i + 2];
    P U = u[a], V = u[b], W = u[c];
    P A = V - U, B = W - V, C = U - W;
    P v = cross(A, B);
    double d = dot(U, v);
    if (d < goal[i] * 1e-16) return 1e50;
    auto [x, y, z] = coeff[i];
    double e = (dot(A, A) * z + dot(B, B) * x + dot(C, C) * y) / d;
    double logd = log(d / goal[i]), w = weight[i];
    E += w * (e + kappa * logd * logd);
    double m = w * (2 * kappa * logd - e) / d;
    P da = A * (2 * z * w / d), db = B * (2 * x * w / d), dc = C * (2 * y * w / d);
    g[a] = g[a] + (dc - da) + cross(V, W) * m;
    g[b] = g[b] + (da - db) + cross(W, U) * m;
    g[c] = g[c] + (db - dc) + cross(U, V) * m;
  }
  for (int i = 0; i < n; i++) g[i] = (g[i] - u[i] * dot(g[i], u[i])) * (dot(u[i], u0[i]) * s[i]);
  return E;
}
// Quadratic fitting between both triangulations; preserve area
struct Pair {
  int a, b, c, d;
};
struct M {
  P v, w, q;
};
P mul(P x, M m) {
  return {dot(m.v, x), dot(m.w, x), dot(m.q, x)};
}
P tx(P x, M m) {
  return m.v * x.x + m.w * x.y + m.q * x.z;
}
extern "C" double evalj(const P* delta, const P* u0, const M* m, P* u, P* g, int n, int f,
                        const int* t, const double* goal, const Pair* pairs, const P* bary,
                        const M* metric, const double* wt, double kappa, double limit, double reg) {
  double E = 0.;
  for (int i = 0; i < n; i++) {
    u[i] = unit(u0[i] + mul(delta[i], m[i]));
    g[i] = {};
  }
  for (int j = 0; j < n; j++) {
    auto [a, b, c, d] = pairs[j];
    auto [x, y, z] = bary[j];
    auto q = u[b] * x + u[c] * y + u[d] * z;
    double inv = 1 / sqrt(dot(q, q));
    P v = q * inv;
    P e = u[a] - v;
    P r = mul(e, metric[j]);
    P t = tx(r * wt[j], metric[j]);
    E += dot(t, e);
    g[a] = g[a] + t;
    P s = (v * dot(t, v) - t) * inv;
    g[b] = g[b] + s * x;
    g[c] = g[c] + s * y;
    g[d] = g[d] + s * z;
  }
  for (int i = 0; i < f; i++) {
    int a = t[3 * i], b = t[3 * i + 1], c = t[3 * i + 2];
    P v = cross(u[b], u[c]);
    double d = dot(u[a], v) / goal[i] - limit;
    if (d >= 0.) continue;
    E += kappa * d * d;
    double w = kappa * d / goal[i];
    g[a] = g[a] + v * w;
    g[b] = g[b] + cross(u[c], u[a]) * w;
    g[c] = g[c] + cross(u[a], u[b]) * w;
  }
  for (int i = 0; i < n; i++) {
    E += reg * dot(delta[i], delta[i]);
    g[i] = tx((g[i] - u[i] * dot(g[i], u[i])) * dot(u[i], u0[i]), m[i]) + delta[i] * reg;
  }
  return .5 * E;
}
