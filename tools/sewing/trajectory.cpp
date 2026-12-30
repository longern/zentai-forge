// Offline differentiable local membrane relaxation, double precision.
// The browser's independent WebGPU whole-garment solves decide acceptance.
// The coarse patch has at most one extra linearized contact per node.
// Differentiation follows the actual sequence of projected momentum steps.
#include "kernels.cpp"
using Pair2 = array<double, 2>;

static V shear_fiber(V d, V g, double k, double compression) {
  const double l = max(d.length(), 1.e-9);
  return (g * (1. - 1. / l) + d * (d.dot(g) / (l * l * l))) *
         (k * (l > 1 ? 1. : compression));
}

struct Patch {
  int nf, nv;
  F *body;
  F *paper;
  V *target;
  V *normals;
  V *fn;
  double *rest;
  double *diagonal;
  double *mass;
  double *opt;
  double *extra;
  V *states;
  V *residual;
  uint16_t *active;
};

extern "C" void evolve(Patch &s, int steps) {
  const int n = s.nv;
  const double b = s.opt[6], h = s.opt[8], momentum = s.opt[9];
  for (int j = 0; j < steps; j++) {
    V *x = s.states + j * n;
    V *old = j ? x - n : x;
    V *f = s.residual + j * n;
    fill(f, f + n, V{});
    forces(s.nf, s.body, x, f, s.rest, s.fn, s.opt);
    for (int i = 0; i < n; i++) {
      V u = s.normals[i], r = x[i] - s.target[i];
      f[i] += r * (b * s.mass[i]);
      V d = r + (x[i] - old[i]) * momentum - f[i] * (h / s.diagonal[i]);
      uint16_t mask = 0;
      if (d.dot(u) < 0) {
        mask = 1;
        d -= u * d.dot(u);
      }
      const auto a = s.extra + 4 * i;
      const V v = {a[0], a[1], a[2]};
      for (int k = 0; k < 6; k++) {
        double gap = a[3] - d.dot(v);
        if (gap <= 0)
          break;
        d += v * gap;
        mask |= 2 << (k * 2);
        if (gap < 1.e-6)
          break;
        double w = d.dot(u);
        if (w >= 0)
          break;
        d -= u * w;
        mask |= 4 << (k * 2);
      }
      s.active[j * n + i] = mask;
      x[n + i] = s.target[i] + d;
    }
  }
}

extern "C" void pullback(Patch &s, int steps, V *terminal, Pair2 *grade) {
  const auto opt = s.opt;
  const auto kx = opt[0], ky = opt[1], low = opt[2], bias = .08 * min(kx, ky);
  const auto b = opt[6], h = opt[8], momentum = opt[9], k0 = opt[10];
  const int n = s.nv;
  vector<V> next(terminal, terminal + n), now(n), before(n), load(n);
  vector<double> dm(n), dk(n);
  for (int j = steps - 1; j >= 0; j--) {
    V *x = s.states + j * n;
    for (int i = 0; i < n; i++) {
      V r = next[i], u = s.normals[i];
      const uint16_t mask = s.active[j * n + i];
      if (mask) {
        const auto a = s.extra + 4 * i;
        const V v = {a[0], a[1], a[2]};
        for (int k = 12; k >= 0; k--)
          if (mask & (1 << k)) {
            V p = (k & 1) ? v : u;
            r -= p * p.dot(r);
          }
      }
      const double inv = 1. / s.diagonal[i];
      load[i] = r * (-h * inv);
      dm[i] = load[i].dot(x[i] - s.target[i]) * b;
      dk[i] = -load[i].dot(s.residual[j * n + i]) * inv;
      now[i] += r * (1. + momentum - b * s.mass[i] * h * inv);
      before[i] = r * (-momentum);
    }
    for (int i = 0; i < s.nf; i++) {
      const F a = s.body[i];
      const auto m = s.rest + 5 * i;
      const V d = x[a[1]] - x[a[0]], e = x[a[2]] - x[a[0]];
      const V p = load[a[1]] - load[a[0]], q = load[a[2]] - load[a[0]];
      const V u = d * m[0] + e * m[2], v = d * m[1] + e * m[3];
      const V g = p * m[0] + q * m[2], l = p * m[1] + q * m[3];
      // P and the exact material Hessian applied to the virtual strain.
      const V plus = fiber((u + v) * M_SQRT1_2, bias, low) * M_SQRT1_2;
      const V minus = fiber((u - v) * M_SQRT1_2, bias, low) * M_SQRT1_2;
      const V gp =
          shear_fiber((u + v) * M_SQRT1_2, (g + l) * M_SQRT1_2, bias, low) *
          M_SQRT1_2;
      const V gm =
          shear_fiber((u - v) * M_SQRT1_2, (g - l) * M_SQRT1_2, bias, low) *
          M_SQRT1_2;
      const double shear = opt[5] * u.dot(v),
                   ds = opt[5] * (g.dot(v) + l.dot(u));
      V U = fiber(u, kx, low) + plus + minus + v * shear;
      V V0 = fiber(v, ky, low) + plus - minus + u * shear;
      V A = shear_fiber(u, g, kx, low) + gp + gm + v * ds + l * shear;
      V B = shear_fiber(v, l, ky, low) + gp - gm + u * ds + g * shear;
      const V N = s.fn[i];
      const double db = u.cross(v).dot(N) - opt[3];
      if (db < 0.) {
        const double z = opt[4] * db,
                     dz = opt[4] * (g.cross(v) + u.cross(l)).dot(N);
        U += v.cross(N) * z;
        V0 += N.cross(u) * z;
        A += v.cross(N) * dz + l.cross(N) * z;
        B += N.cross(u) * dz + N.cross(g) * z;
      }
      const V da = (A * m[0] + B * m[1]) * m[4],
              dc = (A * m[2] + B * m[3]) * m[4];
      now[a[1]] += da;
      now[a[2]] += dc;
      now[a[0]] -= da + dc;
      // Differentiate reference area, shape function gradients, nodal
      // mass, and the diagonal time step. Y is up in F, down on paper.
      const Pair2 gr[] = {
          {-m[0] - m[2], -m[1] - m[3]}, {m[0], m[1]}, {m[2], m[3]}};
      double trace = U.dot(g) + V0.dot(l);
      double s00 = -U.dot(g) - A.dot(u), s01 = -U.dot(l) - A.dot(v);
      double s10 = -V0.dot(g) - B.dot(u), s11 = -V0.dot(l) - B.dot(v);
      for (int k = 0; k < 3; k++) {
        const int id = a[k];
        const auto [x0, y0] = gr[k];
        const double f = k0 * dk[id];
        trace += (dm[id] + b * dk[id]) / 3. + f * (x0 * x0 + y0 * y0);
        s00 -= 2 * f * x0 * x0;
        s01 -= 2 * f * x0 * y0;
        s10 -= 2 * f * x0 * y0;
        s11 -= 2 * f * y0 * y0;
      }
      for (int k = 0; k < 3; k++) {
        const auto [x0, y0] = gr[k];
        auto &out = grade[s.paper[i][k]];
        out[0] += m[4] * (x0 * (trace + s00) + y0 * s10);
        out[1] -= m[4] * (x0 * s01 + y0 * (trace + s11));
      }
    }
    swap(next, now);
    swap(now, before);
  }
}
