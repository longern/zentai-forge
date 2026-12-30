// A sufficient, continuous separation check for one linear motion step.
// Failure means the step has no certificate at the requested resolution.
// The solve that proposes the intermediate coordinates is separate.
#include "contact.cpp"

namespace travel {
constexpr double tol = 1.e-10;
struct Axes {
  V q[27];
  int count = 0;
  bool add(V v) {
    const auto size = v.length();
    if (!(size > tol))
      return false;
    q[count++] = v / size;
    return true;
  }
  bool ok(V n) const {
    double r = n.length();
    if (!(r > 1e-18 && std::isfinite(r)))
      return false;
    for (int i = 0; i < count; i++)
      if (!(n.dot(q[i]) > r * 1.e-10))
        return false;
    return true;
  }
  bool separate() const {
    // Find an open hemisphere containing all nontrivial coefficients.
    // The proposed direction is ALWAYS checked against all inequalities.
    // A parallel pair or numerical issue never causes automatic approval.
    if (!count)
      return false;
    V n{};
    for (int i = 0; i < count; i++) {
      if (n.dot(q[i]) >= 1. - 1e-9)
        continue;
      V p = q[i] / q[i].d2();
      n = p;
      for (int j = 0; j < i; j++) {
        if (n.dot(q[j]) >= 1. - 1e-9)
          continue;
        V line = q[i].cross(q[j]);
        double s = line.d2();
        if (s < 1.e-26)
          return false;
        V o = p + line.cross(q[i]) * ((1. - p.dot(q[j])) / s);
        double lo = -1.e60, hi = 1.e60;
        for (int k = 0; k < j; k++) {
          double a = line.dot(q[k]), b = 1. - o.dot(q[k]);
          if (a > 0)
            lo = max(lo, b / a);
          else if (a < 0)
            hi = min(hi, b / a);
          else if (b > 1.e-10)
            return false;
        }
        if (lo > hi + 1.e-9)
          return false;
        n = o + line * max(lo, min(hi, 0.));
      }
    }
    return ok(n);
  }
};

struct Face {
  V p[3];
  Box bounds() const {
    Box b;
    for (auto v : p)
      b.extend(v);
    return b;
  }
};
Face mid(const Face &x, const Face &y) {
  return {
      {(x.p[0] + y.p[0]) * .5, (x.p[1] + y.p[1]) * .5, (x.p[2] + y.p[2]) * .5}};
}

struct Step {
  F a, b;
  bool permanent[3][3] = {}, touch[3][3] = {};
  int common = 0;
  int ia[3], ib[3];
  int visits = 0, deepest = 0;
  double failTime = 0;
  int maxDepth;
  Step(F u, F v, const int *weld, int depth) : a(u), b(v), maxDepth(depth) {
    if (weld) {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
          permanent[i][j] = a[i] == b[j];
          if (weld[a[i]] == weld[b[j]]) {
            if (common >= 3)
              return;
            ia[common] = i;
            ib[common++] = j;
          }
        }
      for (int i = 0; i < common; i++)
        for (int j = 0; j < common; j++)
          touch[ia[i]][ib[j]] = true;
    }
  }
  V edge(const Face &x, const Face &y) const {
    // A moving line through the two midpoints of the matching corners.
    return ((x.p[ia[1]] - x.p[ia[0]]) + (y.p[ib[1]] - y.p[ib[0]])) * .5;
  }
  bool cert(const Face &x, const Face &X, const Face &y, const Face &Y,
            bool last) const {
    // A common axis strictly separates the two triangles for the entire
    // time interval if all of their vertex differences project positively.
    // Omit only *topologically identical* points. At a merging endpoint
    // enforce strict separation up to, but not on, the intended feature.
    if (common > 2)
      return false;
    Axes axes;
    if (common < 2) {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
          if (permanent[i][j])
            continue;
          if (!axes.add(x.p[i] - y.p[j]))
            return false;
          if (!(last && touch[i][j]) && !axes.add(X.p[i] - Y.p[j]))
            return false;
        }
    } else {
      // A fixed separating normal cannot generally contain a rotating
      // edge. Use n(t) = e(t) cross r instead. Every dot product becomes
      // a quadratic. Require the three Bernstein coefficients positive
      // (except for exact shared-edge zeros), a sufficient interval test.
      const V e = edge(x, y), f = edge(X, Y);
      bool joined = permanent[ia[0]][ib[0]] && permanent[ia[1]][ib[1]];
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
          if (permanent[i][j] || (joined && touch[i][j]))
            continue;
          V d = x.p[i] - y.p[j], D = X.p[i] - Y.p[j];
          if (!axes.add(d.cross(e)))
            return false;
          if (!axes.add((d.cross(f) + D.cross(e)) * .5))
            return false;
          if (!(last && touch[i][j]) && !axes.add(D.cross(f)))
            return false;
        }
    }
    return axes.separate();
  }
  bool check(const Face &x, const Face &X, const Face &y, const Face &Y,
             double l = 0., double r = 1., int depth = 0) {
    visits++;
    deepest = max(deepest, depth);
    if (cert(x, X, y, Y, r == 1.))
      return true;
    if (r < 1. && common == 2 &&
        !(permanent[ia[0]][ib[0]] && permanent[ia[1]][ib[1]])) {
      // Prior to closure, skewed lips may require a tilted plane.
      // All differences are affine over this subinterval. Require
      // strict separation for every distinct pair at both ends.
      Axes axes;
      bool valid = true;
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
          if (permanent[i][j])
            continue;
          valid =
              valid && axes.add(x.p[i] - y.p[j]) && axes.add(X.p[i] - Y.p[j]);
        }
      if (valid && axes.separate())
        return true;
    }
    if (depth >= maxDepth) {
      failTime = .5 * (l + r);
      return false;
    }
    const auto a = mid(x, X), b = mid(y, Y);
    const double m = .5 * (l + r);
    return check(x, a, y, b, l, m, depth + 1) &&
           check(a, X, b, Y, m, r, depth + 1);
  }
};

struct Check {
  BVH &source, &other;
  const V *end;
  const int *weld;
  int depth, capacity;
  int *out;
  double *times;
  int tested = 0, unresolved = 0, visits = 0, deepest = 0;
  Face face(const V *v, F p) const { return {{v[p[0]], v[p[1]], v[p[2]]}}; }
  Box box(const Face &x, const Face &X) const {
    Box b = x.bounds();
    for (V t : X.p)
      b.extend(t);
    return b;
  }
  void compare(int i, const Face &x, const Face &X, const Box &b, int id) {
    const auto &r = other.nodes[id];
    if (!b.overlap(r.box))
      return;
    if (r.l >= 0) {
      compare(i, x, X, b, r.l);
      compare(i, x, X, b, r.r);
      return;
    }
    for (int k = r.start; k < r.end; k++) {
      int j = other.order[k];
      if (weld && j <= i)
        continue;
      auto y = face(other.x.data(), other.f[j]);
      auto Y = weld ? face(end, other.f[j]) : y;
      if (!b.overlap(box(y, Y)))
        continue;
      Step s(source.f[i], other.f[j], weld, depth);
      auto ok = s.check(x, X, y, Y);
      tested++;
      visits += s.visits;
      deepest = max(deepest, s.deepest);
      if (!ok) {
        if (unresolved < capacity) {
          out[3 * unresolved] = i;
          out[3 * unresolved + 1] = j;
          out[3 * unresolved + 2] = s.common;
          times[unresolved] = s.failTime;
        }
        unresolved++;
      }
    }
  }
};
} // namespace travel

extern "C" void trail(BVH *a, const V *end, const int *weld, BVH *body,
                      int depth, int capacity, int *info, int *out,
                      double *times) {
  // Expand all boxes, not just the leaves, to cover the whole sweep.
  // Each tree belongs to a single start configuration.
  for (auto &r : a->nodes)
    for (int k = r.start; k < r.end; k++)
      for (auto i : a->f[a->order[k]])
        r.box.extend(end[i]);
  for (int k = 0; k < 2; k++) {
    travel::Check z{*a,    k ? *body : *a, end, k ? nullptr : weld,
                    depth, capacity,       out, times};
    for (int i = 0; i < (int)a->f.size(); i++) {
      auto x = z.face(a->x.data(), a->f[i]), X = z.face(end, a->f[i]);
      z.compare(i, x, X, z.box(x, X), 0);
    }
    info[0] = z.tested;
    info[1] = z.unresolved;
    info[2] = z.visits;
    info[3] = z.deepest;
    info += 4;
    out += 3 * capacity;
    times += capacity;
  }
}
