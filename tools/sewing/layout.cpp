// Distortion energies for the offline, two-sided layout check.
// During the first stages penalty < 0 selects a regularized symmetric
// area/conformal energy with epsilon = -penalty. Subsequent stages use
// squared distance from a rotation plus a signed area penalty. The
// prescribed sign selects SO(2) on the front and reflections on the back.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
namespace {
constexpr double inf = std::numeric_limits<double>::infinity();
struct V {
  double x, y;
  V operator+(V b) const { return {x + b.x, y + b.y}; }
  V operator-(V b) const { return {x - b.x, y - b.y}; }
  V operator*(double k) const { return {x * k, y * k}; }
  double dot(V b) const { return x * b.x + y * b.y; }
  double cross(V b) const { return x * b.y - y * b.x; }
};
struct Box {
  double l, r, b, t;
  int edge;
};
// A quadratic log barrier is smooth through the activation distance.
double barrier(double d, double h, double k, double &slope) {
  if (d >= h) {
    slope = 0;
    return 0;
  }
  if (d <= 0) {
    slope = 0;
    return inf;
  }
  double a = std::log(d / h), v = h - d;
  slope = k * v * (2 * a - v / d);
  return -k * v * v * a;
}
} // namespace

// During the final refinement the two disks already have a shared
// simple outline. Reject crossing steps and discourage very close
// approaches with an unsigned point-segment barrier. Adjacent intervals
// share an endpoint by construction.
extern "C" double outlineBarrier(int n, int *ids, double *x, double *g) {
  constexpr double h = .32;
  auto p = [&](int i) {
    int j = 2 * ids[i];
    return V{x[j], x[j + 1]};
  };
  auto add = [&](int i, V v) {
    int j = 2 * ids[i];
    g[j] += v.x;
    g[j + 1] += v.y;
  };
  auto next = [=](int i) { return (i + 1) % n; };
  std::vector<Box> sweep(n);
  double energy = 0;
  for (int i = 0; i < n; i++) {
    V a = p(i), b = p(next(i));
    if ((b - a).dot(b - a) < 1e-16)
      return inf;
    sweep[i] = {std::min(a.x, b.x), std::max(a.x, b.x), std::min(a.y, b.y),
                std::max(a.y, b.y), i};
  }
  std::sort(sweep.begin(), sweep.end(),
            [](const Box &a, const Box &b) { return a.l < b.l; });
  auto push = [&](int i, int j) {
    int k = next(j);
    V d = p(k) - p(j), a = p(i) - p(j);
    double t = std::clamp(a.dot(d) / d.dot(d), 0., 1.);
    V sep = a - d * t;
    double d2 = sep.dot(sep);
    if (d2 >= h * h)
      return;
    double l = std::sqrt(d2), slope = 0;
    energy += barrier(l, h, 8., slope);
    V u = sep * (slope / std::max(l, 1e-13));
    add(i, u);
    add(j, u * (t - 1));
    add(k, u * (-t));
  };
  for (int i = 0; i < n; i++) {
    const auto &a = sweep[i];
    for (int j = i + 1; j < n && sweep[j].l < a.r + h; ++j) {
      const auto &b = sweep[j];
      int u = a.edge, v = b.edge;
      if (b.t < a.b - h || a.t < b.b - h || next(u) == v || next(v) == u)
        continue;
      V l = p(u), m = p(next(u)), q = p(v), r = p(next(v));
      if ((m - l).cross(q - l) * (m - l).cross(r - l) < 0 &&
          (r - q).cross(l - q) * (r - q).cross(m - q) < 0)
        return inf;
      push(u, v);
      push(next(u), v);
      push(v, u);
      push(next(v), u);
    }
  }
  return energy;
}
extern "C" double layer(int n, int *t, double *g, double *w, double *s,
                        double *x, double *o, double penalty, double floor,
                        double *dets, double tensile) {
  double e = 0;
  for (int i = 0; i < n; ++i, t += 3, g += 6) {
    double p = 0, q = 0, r = 0, u = 0;
    for (int j = 0; j < 3; ++j) {
      p += x[2 * t[j]] * g[2 * j];
      q += x[2 * t[j]] * g[2 * j + 1];
      r += x[2 * t[j] + 1] * g[2 * j];
      u += x[2 * t[j] + 1] * g[2 * j + 1];
    }
    double h = s[i], J = h * (p * u - r * q);
    dets[i] = J;
    double a = p + h * u, b = r - h * q;
    double len = std::sqrt(a * a + b * b + 1e-14);
    a /= len;
    b /= len;
    double wt = w[i], P, Q, R, U;
    if (penalty < 0.) {
      double eps = -penalty;
      double v = std::sqrt(J * J + eps * eps);
      double chi = J >= 0 ? .5 * (J + v) : .5 * eps * eps / (v - J);
      double en =
          .5 * (p * p + q * q + r * r + u * u + floor * (J * J + 1)) / chi;
      double d = wt * h * (floor * J / chi - en / v);
      P = p * wt / chi + d * u;
      Q = q * wt / chi - d * r;
      R = r * wt / chi - d * q;
      U = u * wt / chi + d * p;
      e += en * wt;
    } else {
      double gap = std::min(0., J - floor);
      e += wt * .5 *
           (p * p + r * r + q * q + u * u - 2 * len + 2 + penalty * gap * gap);
      double c = penalty * h * gap;
      if (tensile > 0.) {
        double slope = 0;
        e += wt * barrier(J, floor, 95., slope);
        c += slope * h;
      }
      P = wt * (p - a + c * u);
      Q = wt * (q + h * b - c * r);
      R = wt * (r - b - c * q);
      U = wt * (u - h * a + c * p);
      // Tiny cut triangles at high-curvature folds barely affect the
      // integral energy. Penalize local overextension without clamping
      // or changing the Jacobian used by the independent layout audit.
      // For a 2x2 map sigma_max = (|conformal| + |anticonformal|) / 2.
      double m = p - h * u, n = r + h * q;
      double len2 = std::sqrt(m * m + n * n + 1e-14);
      double excess = .5 * (len + len2) - 1.39;
      if (excess > 0. && tensile > 0.) {
        // First untangle with the area term alone. Ramp the stretch
        // term only once the two layers have well-defined orientations.
        double gain = .5 * wt * tensile * excess;
        e += gain * excess;
        m /= len2;
        n /= len2;
        P += gain * (a + m);
        Q += gain * h * (n - b);
        R += gain * (b + n);
        U += gain * h * (a - m);
      }
    }
    for (int j = 0; j < 3; ++j) {
      o[2 * t[j]] += P * g[2 * j] + Q * g[2 * j + 1];
      o[2 * t[j] + 1] += R * g[2 * j] + U * g[2 * j + 1];
    }
  }
  return e;
}
