// Fast reference projection and triangle-intersection audit for the offline binder.
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>
#include <cstdint>
using namespace std;
struct V {
  double x, y, z;
  inline double &operator[](int i) { return (&x)[i]; }
  inline double operator[](int i) const { return (&x)[i]; }
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  V operator*(double t) const { return {x * t, y * t, z * t}; }
  V operator/(double t) const { return *this * (1. / t); }
  V &operator+=(V b) { return *this = *this + b; }
  V &operator-=(V b) { return *this = *this - b; }
  double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
  V cross(V b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
  double d2() const { return x * x + y * y + z * z; }
  double length() const { return sqrt(d2()); }
  V unit() const { return *this / max(1e-20, length()); }
};
using F = array<int, 3>;
struct Box {
  V lo = {1e40, 1e40, 1e40}, hi = {-1e40, -1e40, -1e40};
  void extend(V p) {
    for (int i = 0; i < 3; i++) {
      lo[i] = min(lo[i], p[i]);
      hi[i] = max(hi[i], p[i]);
    }
  }
  bool overlap(const Box &b) const {
    for (int i = 0; i < 3; i++)
      if (hi[i] < b.lo[i] || b.hi[i] < lo[i])
        return false;
    return true;
  }
  double d2(V p) const {
    double r = 0;
    for (int i = 0; i < 3; i++) {
      double v = max(max(lo[i] - p[i], p[i] - hi[i]), 0.);
      r += v * v;
    }
    return r;
  }
};
struct Node {
  Box box;
  int l = -1, r = -1, start, end;
};
struct Hit {
  int face = -1;
  double d2 = 1e40;
  V bary, p;
};
inline V closest(V q, V a, V b, V c) {
  V ab = b - a, ac = c - a, ap = q - a;
  double d1 = ab.dot(ap), d2 = ac.dot(ap);
  if (d1 <= 0 && d2 <= 0)
    return {1, 0, 0};
  V bp = q - b;
  double d3 = ab.dot(bp), d4 = ac.dot(bp);
  if (d3 >= 0 && d4 <= d3)
    return {0, 1, 0};
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    double u = d1 / max(1e-24, d1 - d3);
    return {1 - u, u, 0};
  }
  V cp = q - c;
  double d5 = ab.dot(cp), d6 = ac.dot(cp);
  if (d6 >= 0 && d5 <= d6)
    return {0, 0, 1};
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    double v = d2 / max(1e-24, d2 - d6);
    return {1 - v, 0, v};
  }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 >= d3 && d5 >= d6) {
    double t = (d4 - d3) / max(1e-24, d4 - d3 + d5 - d6);
    return {0, 1 - t, t};
  }
  double d = 1. / max(1e-24, va + vb + vc);
  return {va * d, vb * d, vc * d};
}
struct BVH {
  vector<Node> nodes;
  vector<V> centers;
  vector<int> order;
  vector<F> f;
  vector<V> x;
  BVH(int n, V *X, int m, F *T) : centers(m), order(m), f(T, T + m), x(X, X + n) {
    for (int i = 0; i < m; i++) {
      order[i] = i;
      auto [a, b, c] = f[i];
      centers[i] = (x[a] + x[b] + x[c]) / 3.;
    }
    nodes.reserve(m * 2);
    build(0, m);
  }
  int build(int a, int b) {
    int id = nodes.size();
    nodes.emplace_back();
    Node &nd = nodes[id];
    nd.start = a;
    nd.end = b;
    Box bb;
    for (int i = a; i < b; i++) {
      int j = order[i];
      bb.extend(centers[j]);
      for (int v : f[j])
        nd.box.extend(x[v]);
    }
    if (b - a > 6) {
      V d = bb.hi - bb.lo;
      int k = d.x > d.y ? 0 : 1;
      if (d[2] > d[k])
        k = 2;
      int mid = (a + b) / 2;
      nth_element(order.begin() + a, order.begin() + mid, order.begin() + b,
                  [&](int p, int q) { return centers[p][k] < centers[q][k]; });
      nd.l = build(a, mid);
      nd.r = build(mid, b);
    }
    return id;
  }
  inline void probe(V q, int i, Hit &out) const {
    auto [a, b, c] = f[i];
    V w = closest(q, x[a], x[b], x[c]);
    V p = x[a] * w.x + x[b] * w.y + x[c] * w.z;
    double d2 = (p - q).d2();
    if (d2 < out.d2) {
      out.face = i;
      out.bary = w;
      out.d2 = d2;
      out.p = p;
    }
  }
  void search(V q, int id, Hit &out) const {
    auto &node = nodes[id];
    if (node.l < 0) {
      for (int j = node.start; j < node.end; j++)
        probe(q, order[j], out);
    } else {
      int a = node.l, b = node.r;
      double l = nodes[a].box.d2(q), r = nodes[b].box.d2(q);
      if (l > r) {
        swap(a, b);
        swap(l, r);
      }
      if (l < out.d2)
        search(q, a, out);
      if (r < out.d2)
        search(q, b, out);
    }
  }
};
extern "C" {
BVH *tree(int n, V *x, int m, F *t) { return new BVH(n, x, m, t); }
void release(BVH *b) { delete b; }
void query(BVH *b, int n, V *q, int *id, V *pos, V *w) {
#pragma omp parallel for schedule(static) if (n >= 8192) num_threads(3)
  for (int i = 0; i < n; i++) {
    Hit hit;
    if (id[i] >= 0 && id[i] < (int)b->f.size())
      b->probe(q[i], id[i], hit);
    b->search(q[i], 0, hit);
    id[i] = hit.face;
    pos[i] = hit.p;
    w[i] = hit.bary;
  }
}
}
static bool segment(V p, V q, V a, V b, V c, double &t) {
  const double eps = 1e-10;
  V d = q - p, e = b - a, h = c - a;
  V n = e.cross(h);
  double s = n.dot(p - a), u = n.dot(q - a);
  if (s * u > 0 || fabs(s - u) < eps)
    return false;
  t = s / (s - u);
  V rel = (p - a) + d * t;
  double x = rel.cross(h).dot(n), y = e.cross(rel).dot(n);
  return (x >= -eps && y >= -eps && x + y <= n.d2() + eps);
}
static bool inside(V p, V a, V b, V c) {
  V w = closest(p, a, b, c);
  return min({w.x, w.y, w.z}) > 1e-9 && (a * w.x + b * w.y + c * w.z - p).d2() < 1e-17;
}
static bool crossTriangles(const BVH &a, int i, const BVH &b, int j, bool self) {
  F p = a.f[i], q = b.f[j];
  int common = 0;
  if (self) {
    if (i >= j)
      return false;
    for (auto u : p)
      for (auto v : q)
        if (u == v)
          common++;
    if (common >= 2)
      return false;
  }
  for (int k = 0; k < 3; k++) {
    double t;
    if (!common || (find(q.begin(), q.end(), p[k]) == q.end() &&
                    find(q.begin(), q.end(), p[(k + 1) % 3]) == q.end())) {
      if (segment(a.x[p[k]], a.x[p[(k + 1) % 3]], b.x[q[0]], b.x[q[1]], b.x[q[2]], t))
        return true;
    }
    if (!common || (find(p.begin(), p.end(), q[k]) == p.end() &&
                    find(p.begin(), p.end(), q[(k + 1) % 3]) == p.end())) {
      if (segment(b.x[q[k]], b.x[q[(k + 1) % 3]], a.x[p[0]], a.x[p[1]], a.x[p[2]], t))
        return true;
    }
  }
  if (!common) {
    for (int k = 0; k < 3; k++) {
      if (inside(a.x[p[k]], b.x[q[0]], b.x[q[1]], b.x[q[2]]) ||
          inside(b.x[q[k]], a.x[p[0]], a.x[p[1]], a.x[p[2]]))
        return true;
    }
  }
  return false;
}
static void walk(const BVH &a, int i, const Box &box, const BVH &b, int now, bool self, int &n,
                 int limit, int *pairs) {
  auto &nd = b.nodes[now];
  if (!box.overlap(nd.box))
    return;
  if (nd.l >= 0) {
    walk(a, i, box, b, nd.l, self, n, limit, pairs);
    walk(a, i, box, b, nd.r, self, n, limit, pairs);
  } else
    for (int k = nd.start; k < nd.end; k++) {
      int j = b.order[k];
      if (crossTriangles(a, i, b, j, self)) {
        if (n < limit) {
          pairs[2 * n] = i;
          pairs[2 * n + 1] = j;
        }
        n++;
      }
    }
}
extern "C" int crossings(BVH *a, BVH *b, int limit, int *pairs) {
  int n = 0;
  for (int i = 0; i < (int)a->f.size(); i++) {
    Box bb;
    for (int j : a->f[i])
      bb.extend(a->x[j]);
    walk(*a, i, bb, *b, 0, a == b, n, limit, pairs);
  }
  return n;
}
// Offline registration energy. Principal derivative in a fixed unit fibre basis.
struct R {
  double b0, b1, c0, c1, area;
};
struct Coeff {
  double metric, orient, cap, ceiling, floor, angle, diag, normal;
};
extern "C" double membrane(int n, F *faces, V *X, V *G, R *rest, V *normal, Coeff *w, double *out) {
  double E = 0;
  for (int i = 0; i < n; i++) {
    const auto [a, b, c] = faces[i];
    const R r = rest[i];
    const auto N = normal[i];
    V ab = X[b] - X[a], ac = X[c] - X[a];
    V u = ab * r.b0 + ac * r.c0;
    V v = ab * r.b1 + ac * r.c1;
    double aa = u.d2(), cc = v.d2(), bb = u.dot(v);
    double disc = sqrt((aa - cc) * (aa - cc) + 4 * bb * bb);
    double h = sqrt(max(1e-18, .5 * (aa + cc + disc)));
    double l = sqrt(max(1e-18, .5 * (aa + cc - disc)));
    double px = disc < 1e-12 ? 1. : .5 * (1 + (aa - cc) / disc);
    double py = disc < 1e-12 ? 0. : bb / disc;
    const double A = r.area;
    double dh = h - 1, dl = l - 1;
    double mx = max(0., h - w->ceiling), mx2 = max(0., l - w->ceiling);
    double sh = w->metric * dh + w->cap * mx;
    double sl = w->metric * dl + w->cap * mx2;
    double J = N.dot(u.cross(v)), z = min(0., J - w->floor);
    double du = u.dot(N), dv = v.dot(N);
    double dot = aa - cc;
    double lambda = sh / h, mu = sl / l;
    double alpha = lambda * px + mu * (1 - px), beta = (lambda - mu) * py,
           gamma = lambda * (1 - px) + mu * px;
    double e = w->metric * (dh * dh + dl * dl) + w->cap * (mx * mx + mx2 * mx2) + w->orient * z * z +
               w->angle * (du * du + dv * dv) + w->diag * (dot * dot + 4 * bb * bb) * .125;
    alpha += w->diag * .25 * dot;
    gamma -= w->diag * .25 * dot;
    beta += w->diag * .5 * bb;
    V gu = (u * alpha + v * beta + v.cross(N) * (z * w->orient) + N * (du * w->angle)) * A;
    V gv = (u * beta + v * gamma + N.cross(u) * (z * w->orient) + N * (dv * w->angle)) * A;
    V gb = gu * r.b0 + gv * r.b1, gc = gu * r.c0 + gv * r.c1;
    G[a] -= gb + gc;
    G[b] += gb;
    G[c] += gc;
    E += A * .5 * e;
    if (out) {
      out[4 * i] = h;
      out[4 * i + 1] = l;
      out[4 * i + 2] = J;
      out[4 * i + 3] = e;
    }
  }
  return E;
}
static void searchDirected(const BVH &b, V q, int now, V dir, const V *fn, double penalty, Hit &res) {
  auto &nd = b.nodes[now];
  if (nd.l >= 0) {
    int a = nd.l, c = nd.r;
    double l = b.nodes[a].box.d2(q), r = b.nodes[c].box.d2(q);
    if (l > r) {
      swap(l, r);
      swap(a, c);
    }
    if (l < res.d2)
      searchDirected(b, q, a, dir, fn, penalty, res);
    if (r < res.d2)
      searchDirected(b, q, c, dir, fn, penalty, res);
  } else {
    for (int i = nd.start; i < nd.end; i++) {
      int j = b.order[i];
      double diff = max(0., .65 - fn[j].dot(dir));
      double k = penalty * diff * diff;
      if (k >= res.d2)
        continue;
      Hit hit;
      b.probe(q, j, hit);
      hit.d2 += k;
      if (hit.d2 < res.d2)
        res = hit;
    }
  }
}
extern "C" void directed(BVH *b, int n, V *q, V *dir, V *fn, double thick, int *id, V *pos, V *w) {
#pragma omp parallel for schedule(static) if (n >= 8192) num_threads(3)
  for (int i = 0; i < n; i++) {
    Hit hit;
    searchDirected(*b, q[i], 0, dir[i], fn, thick * thick, hit);
    id[i] = hit.face;
    pos[i] = hit.p;
    w[i] = hit.bary;
  }
}
// Project the two columns of a surface differential onto admissible singular values.
extern "C" void projectGrad(int n, V *field, V *normal, V *out, double lo, double hi, double k, double c,
                            double ang) {
  for (int i = 0; i < n; i++) {
    V u = field[2 * i], v = field[2 * i + 1];
    V N = normal[i];
    u -= N * (ang * N.dot(u));
    v -= N * (ang * N.dot(v));
    double aa = u.d2(), bb = u.dot(v), cc = v.d2();
    double theta = .5 * atan2(2 * bb, aa - cc);
    double x = cos(theta), y = sin(theta);
    V a = u * x + v * y, b = v * x - u * y;
    double h = max(a.length(), 1e-12), l = max(b.length(), 1e-12);
    a = a / h;
    b = b / l;
    // Orientation correction across the smaller of the two singular axes.
    double comp = a.cross(b).dot(N);
    if (comp < 0) {
      b = N.cross(a).unit();
      l = 0;
    }
    const auto prox = [&](double t) { return max(lo, min(hi, t + (1. - t) * (t > 1 ? k : c))); };
    a = a * prox(h);
    b = b * prox(l);
    out[i * 2] = a * x - b * y;
    out[i * 2 + 1] = a * y + b * x;
  }
}
static void clipSing(V &u, V &v, double hi, double k = 0, double c = 0) {
  double aa = u.d2(), bb = u.dot(v), cc = v.d2();
  double theta = .5 * atan2(2 * bb, aa - cc);
  double x = cos(theta), y = sin(theta);
  V a = u * x + v * y, b = v * x - u * y;
  double h = max(a.length(), 1.e-10), l = max(b.length(), 1.e-10);
  const auto prox = [&](double t) { return min(hi, t + (1. - t) * (t > 1 ? k : c)); };
  a = a * (prox(h) / h);
  b = b * (prox(l) / l);
  u = a * x - b * y;
  v = a * y + b * x;
}
extern "C" void tangentGrad(int n, V *field, V *base, V *normal, V *out, double lo, double hi, double k,
                            double c, double ang) {
  for (int i = 0; i < n; i++) {
    V u = field[2 * i], v = field[2 * i + 1];
    V N = normal[i];
    V a = base[2 * i], b = base[2 * i + 1];
    if (N.d2() < .9)
      N = a.cross(b).unit();
    V T = (a - N * N.dot(a) + b.cross(N)).unit();
    V S = N.cross(T);
    u -= N * (ang * N.dot(u));
    v -= N * (ang * N.dot(v));
    clipSing(u, v, hi, k, c);
    for (int l = 0; l < 6; l++) {
      double p = u.dot(T), q = v.dot(S), h = (v.dot(T) + u.dot(S)) * .5;
      double m = .5 * (p + q), d = .5 * (p - q), r = sqrt(d * d + h * h);
      if (m - r >= lo - 1e-9)
        break;
      double low = lo - (m - r), high = max(0., lo - (m + r));
      double part = (high - low) * .5 / max(1e-10, r);
      u += T * ((high + low) * .5 + part * d) + S * (part * h);
      v += S * ((high + low) * .5 - part * d) + T * (part * h);
      if (u.d2() + v.d2() > hi * hi)
        clipSing(u, v, hi);
    }
    out[2 * i] = u;
    out[2 * i + 1] = v;
  }
}
