// Spherical cotangent regularization, one constrained vertex update at a time.
#include "vectors.hpp"
struct H {
  int b, c;
  double w, d, e;
};
struct N {
  P u;
  double w;
};
extern "C" int relax(P* u, int size, const int* t, int faces, const double* goal, int loops,
                     double k, const double* coeff) {
  vector<vector<H>> E(size);
  for (int f = 0; f < faces; f++, t += 3) {
    for (int j = 0; j < 3; j++)
      E[t[j]].push_back(H{t[(j + 1) % 3], t[(j + 2) % 3], goal[f], coeff[3 * f + (j + 2) % 3],
                          coeff[3 * f + (j + 1) % 3]});
  }
  vector<N> work;
  for (int k0 = 0; k0 < loops; k0++) {
    for (int p = 0; p < size; p++) {
      const int i = (k0 % 2 ? p : size - 1 - p);
      const P x = u[i], X = unit(cross(x, abs(x.z) < .8 ? P{0, 0, 1} : P{1, 0, 0})),
              Y = cross(x, X);
      work.clear();
      P mean{};
      double total = 0, gx = 0, gy = 0, xx = 0, xy = 0, yy = 0;
      for (auto h : E[i]) {
        P a = u[h.b], b = u[h.c], d = cross(a, b);
        double det = dot(d, x);
        if (!(det > 0)) return i + 1;
        P n = d * (1 / det);
        double A = dot(X, n), B = dot(Y, n);
        work.push_back({n, h.w});
        total += h.w;
        mean = mean + a * h.d + b * h.e;
        gx += h.w * A;
        gy += h.w * B;
        xx += h.w * A * A;
        yy += h.w * B * B;
        xy += h.w * A * B;
      }
      mean = mean * (2 * k);
      gx += dot(mean, X);
      gy += dot(mean, Y);
      double lambda = total + max(0., dot(mean, x));
      xx += lambda;
      yy += lambda;
      P d = (X * (yy * gx - xy * gy) + Y * (xx * gy - xy * gx)) * (1 / (xx * yy - xy * xy));
      double step = 1.62;
      for (auto a : work)
        if (dot(a.u, d) < 0) step = min(step, -.85 / dot(a.u, d));
      for (int m = 0; m < 8; m++) {
        auto z = d * step;
        double norm = sqrt(1 + dot(z, z));
        auto y = (x + z) * (1 / norm);
        double change = dot(x - y, mean) + total * log(norm);
        for (auto a : work) change -= a.w * log(1 + dot(a.u, z));
        if (change <= 1.e-15) {
          u[i] = y;
          break;
        }
        step *= .5;
      }
    }
  }
  return 0;
}
