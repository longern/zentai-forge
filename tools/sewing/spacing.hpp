// Distance between two linear triangles divided by their interpolated
// total half-thickness. A zero-thickness common rim is legal. Subtracting
// the nominal offset from an ordinary closest pair misses the minimum
// when the thickness varies. No table projection is used here.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace spacing {
struct Vec {
  double x, y, z;
  Vec operator+(Vec v) const { return {x + v.x, y + v.y, z + v.z}; }
  Vec operator-(Vec v) const { return {x - v.x, y - v.y, z - v.z}; }
  Vec operator*(double a) const { return {x * a, y * a, z * a}; }
  double dot(Vec v) const { return x * v.x + y * v.y + z * v.z; }
  Vec cross(Vec v) const {
    return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x};
  }
};
struct Triangle {
  Vec x[3];
  double h[3];
  // The largest thickness at the origin of a face or edge keeps
  // homogeneous coordinates defined even for an edge on the rim.
  int pivot = 0;
  double lo = 1.e100, hi = -1.e100;
  void add(int j, Vec v, double w) {
    x[j] = v;
    h[j] = w;
    if (w > h[pivot])
      pivot = j;
    lo = std::min(lo, v.z);
    hi = std::max(hi, v.z);
  }
  std::array<int, 2> edge(int i) const {
    int j = (i + 1) % 3;
    if (h[i] < h[j])
      std::swap(i, j);
    return {i, j};
  }
};
// A point of the normalized difference hull together with its
// homogeneous weights. Optional quadratic regularization chooses a
// unique witness even when entire features are parallel. This
// regularization is used in the force model only, never in the
// verification of Euclidean spacing.
struct Element {
  Vec d{};
  std::array<double, 6> w{};
  double dot(const Element &v, double eps2) const {
    double sum = 0.;
    for (int k = 0; k < 6; k++)
      sum += w[k] * v.w[k];
    return d.dot(v.d) + eps2 * sum;
  }
  void add(const Element &v, double s) {
    d = d + v.d * s;
    for (int k = 0; k < 6; k++)
      w[k] += s * v.w[k];
  }
  void scale(double s) {
    d = d * s;
    for (auto &z : w)
      z *= s;
  }
};
struct Distance {
  double d2;
  Vec offset{};
  std::array<double, 6> weights{};
  explicit Distance(double limit) : d2(limit * limit) {}
  // A strictly convex quadratic program over a product of triangles,
  // written in the homogeneous variables above. The active set always
  // has positive total thickness. The regularized problem can involve
  // all six vertices. The mask selects the entire domain of a term
  // (triangle pair, point-face or edge-edge), never its active subset.
  bool smooth(const Triangle &a, const Triangle &b, double eps2,
              Element *basis = nullptr, int *dimension = nullptr,
              unsigned domain = 63) {
    if (eps2 == 0.)
      return true;
    bool active[6];
    for (int i = 0; i < 6; i++)
      active[i] = weights[i] != 0.;
    Element local[4];
    if (!basis)
      basis = local;
    for (int iteration = 0; iteration < 28; iteration++) {
      int p = -1, q = -1;
      for (int i = 0; i < 3; i++) {
        if (active[i] && (p < 0 || a.h[i] > a.h[p]))
          p = i;
        if (active[i + 3] && (q < 0 || b.h[i] > b.h[q]))
          q = i;
      }
      if (p < 0 || q < 0 || a.h[p] + b.h[q] <= 0.)
        return false;
      double S = 1. / (a.h[p] + b.h[q]);
      Element origin;
      origin.w[p] = S;
      origin.w[3 + q] = -S;
      origin.d = (a.x[p] - b.x[q]) * S;
      Element best = origin;
      int n = 0;
      for (int i = 0; i < 6; i++)
        if (active[i] && i != p && i != q + 3) {
          auto &side = i < 3 ? a : b;
          int j = i < 3 ? p : q;
          Element v;
          v.w[i] = 1.;
          v.w[i < 3 ? p : 3 + q] = -1.;
          v.d = side.x[i % 3] - side.x[j];
          v.add(origin, (i < 3 ? -1. : 1.) * (side.h[i % 3] - side.h[j]));
          for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < n; k++)
              v.add(basis[k], -v.dot(basis[k], eps2));
          double den = v.dot(v, eps2);
          if (!(den > 0.))
            return false;
          v.scale(1. / std::sqrt(den));
          basis[n++] = v;
          best.add(v, -best.dot(v, eps2));
        }
      // Stay on a feasible segment when an unconstrained
      // minimizer exits the current face.
      int leave = -1;
      double step = 1.;
      for (int i = 0; i < 6; i++)
        if (active[i] && (i < 3 ? 1. : -1.) * best.w[i] < -1.e-12) {
          double t = weights[i] / (weights[i] - best.w[i]);
          if (t <= step) {
            step = std::max(t, 0.);
            leave = i;
          }
        }
      if (leave >= 0) {
        for (int i = 0; i < 6; i++)
          weights[i] += step * (best.w[i] - weights[i]);
        active[leave] = false;
        weights[leave] = 0.;
        continue;
      }
      weights = best.w;
      offset = best.d;
      d2 = best.dot(best, eps2);
      int enter = -1;
      double violation = -1.e-11;
      for (int i = 0; i < 6; i++)
        if (!active[i] && (domain & (1u << i))) {
          auto &side = i < 3 ? a : b;
          int j = i < 3 ? p : q;
          double f = (side.x[i % 3] - side.x[j]).dot(offset) -
                     eps2 * weights[i < 3 ? p : 3 + q];
          double g = (i < 3 ? f : -f) - (side.h[i % 3] - side.h[j]) * d2;
          if (g < violation) {
            enter = i;
            violation = g;
          }
        }
      if (enter < 0) {
        if (dimension)
          *dimension = n;
        return true;
      }
      active[enter] = true;
    }
    return false;
  }
  // If T = hA(a) + hB(b), the weights are (a,-b)/T. Their
  // feasible set is polyhedral. Minimize |sum(weight_i x_i)|.
  // For positive separation a minimizer exists with <=4 nonzero
  // weights (a supporting plane in R^3 plus two equalities).
  // Parallel features also attain the minimum on their boundary.
  bool keep(Vec v) {
    double l = v.dot(v);
    if (!(l < d2))
      return false;
    offset = v;
    d2 = l;
    weights.fill(0.);
    return true;
  }
  static bool common(const Triangle &a, int i, const Triangle &b, int j) {
    Vec r = a.x[i] - b.x[j];
    return a.h[i] + b.h[j] == 0. && r.dot(r) == 0.;
  }
  static bool project(Vec d, Vec v, Vec w, double &s, double &t, Vec &p) {
    // Cross products avoid subtracting nearly equal dot products.
    Vec n = v.cross(w);
    double den = n.dot(n);
    if (!(den > 0.))
      return false;
    s = n.dot(w.cross(d)) / den;
    t = n.dot(d.cross(v)) / den;
    if (!(s > 0. && t > 0.))
      return false;
    p = d + v * s + w * t;
    return true;
  }
  void vertex(const Triangle &a, const Triangle &b, int i, bool swapped) {
    double sign = swapped ? -1. : 1.;
    int u = swapped ? 3 : 0, v = 3 - u;
    for (int j = 0; j < 3; j++) {
      auto [l, r] = b.edge(j);
      // A coincident zero-support corner is a null generator.
      // Subtract its two weights together until one feature
      // reaches its boundary. The lower-dimensional tests cover
      // it exactly without ever forming an ill-conditioned basis.
      if (common(a, i, b, l) || common(a, i, b, r))
        continue;
      double h = a.h[i] + b.h[l];
      if (h == 0.)
        continue;
      Vec d = (a.x[i] - b.x[l]) * (sign / h);
      double dh = b.h[r] - b.h[l];
      Vec tangent = (b.x[l] - b.x[r]) * sign - d * dh;
      double den = tangent.dot(tangent);
      if (!(den > 0.))
        continue;
      double t = -tangent.dot(d) / den, S = (1. - dh * t) / h;
      if (t > 0. && t < S && keep(d + tangent * t)) {
        weights[u + i] = sign * S;
        weights[v + l] = -sign * (S - t);
        weights[v + r] = -sign * t;
      }
    }
    int l = b.pivot, r = (l + 1) % 3, k = (l + 2) % 3;
    for (int j = 0; j < 3; j++)
      if (common(a, i, b, j))
        return;
    double h = a.h[i] + b.h[l];
    if (h == 0.)
      return;
    Vec d = (a.x[i] - b.x[l]) * (sign / h);
    double dh = b.h[r] - b.h[l], dk = b.h[k] - b.h[l];
    Vec V = (b.x[l] - b.x[r]) * sign - d * dh;
    Vec W = (b.x[l] - b.x[k]) * sign - d * dk;
    double t, q;
    Vec p;
    if (!project(d, V, W, t, q, p))
      return;
    double S = (1. - dh * t - dk * q) / h;
    if (t + q < S && keep(p)) {
      weights[u + i] = sign * S;
      weights[v + l] = -sign * (S - t - q);
      weights[v + r] = -sign * t;
      weights[v + k] = -sign * q;
    }
  }
  void search(const Triangle &a, const Triangle &b) {
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        double h = a.h[i] + b.h[j];
        if (h > 0. && keep((a.x[i] - b.x[j]) * (1. / h))) {
          weights[i] = 1. / h;
          weights[j + 3] = -1. / h;
        }
      }
    for (int i = 0; i < 3; i++) {
      vertex(a, b, i, false);
      vertex(b, a, i, true);
    }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        auto [l, r] = a.edge(i);
        auto [k, m] = b.edge(j);
        if (common(a, l, b, k) || common(a, l, b, m) || common(a, r, b, k) ||
            common(a, r, b, m))
          continue;
        double h = a.h[l] + b.h[k];
        if (h == 0.)
          continue;
        Vec d = (a.x[l] - b.x[k]) * (1. / h);
        double dh = a.h[r] - a.h[l], dk = b.h[m] - b.h[k];
        Vec V = a.x[r] - a.x[l] - d * dh;
        Vec W = b.x[k] - b.x[m] - d * dk;
        double t, q;
        Vec p;
        if (!project(d, V, W, t, q, p))
          continue;
        double S = (1. - dh * t - dk * q) / h;
        if (t < S && q < S && keep(p)) {
          weights[l] = S - t;
          weights[r] = t;
          weights[k + 3] = q - S;
          weights[m + 3] = -q;
        }
      }
  }
};
} // namespace spacing
