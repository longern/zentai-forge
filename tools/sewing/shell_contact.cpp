// Unpinned standing experiment. Rigid mandrel and moving sewn triangles.
// A BVH may discard only pairs whose entire convex hulls are separated.
// Use an independent continuous intersection certificate for accepted moves.
#include "contact.cpp"
#include "spacing.hpp"

namespace contact3 {
using spacing::Distance;
using spacing::Element;
using spacing::Triangle;
struct Facet {
  Triangle q;
  Box box;
  V p, n;
  F id;
  double area;
  const double *weights = nullptr;
  Facet(const BVH &b, int f, const double *rest) : id(b.f[f]) {
    p = b.x[id[0]];
    V cross = (b.x[id[1]] - p).cross(b.x[id[2]] - p);
    n = cross.unit();
    area = rest ? rest[f] : cross.length() * .5;
    for (int j = 0; j < 3; ++j) {
      auto point = b.x[id[j]];
      box.extend(point);
      q.add(j, {point.x, point.y, point.z}, .5);
    }
  }
  bool apart(const Facet &other, double limit) const {
    double lo = 1.e40, hi = -1.e40;
    for (auto v : other.q.x) {
      double d = n.dot(V{v.x, v.y, v.z} - p);
      lo = min(lo, d);
      hi = max(hi, d);
    }
    return lo >= limit || hi <= -limit;
  }
};
struct Records {
  int capacity;
  int *vertices;
  V *values;
  double *negative;
  double *skin;
  int rows = 0;
  int next(const Facet &a, const Facet &b, bool self) {
    int row = rows++;
    if (row < capacity)
      for (int j = 0; j < 6; j++)
        vertices[row * 6 + j] = j < 3 ? a.id[j] : self ? b.id[j - 3] : -1;
    return row;
  }
};
struct Run {
  const BVH &other;
  const vector<Facet> &tabs;
  bool self;
  double reach, stiffness, eps;
  V *gradient;
  Records &output;
  double least, energy = 0., load = 0., smoothLeast = 1.e40;
  int tested = 0, active = 0;
  // Each point and edge has exactly one owner and its own tributary
  // area. Point-triangle and edge-edge barriers retain contact on
  // near-parallel patches when the closest triangle witness switches.
  // These domains have constant unit pair thickness in spacing::Distance.
  void point(const Facet &a, const Facet &b, int face, int i, bool flip) {
    auto &p = flip ? b : a;
    auto &q = flip ? a : b;
    if (!p.weights[i])
      return;
    Distance pair(reach);
    for (int j = 0; j < 3; j++) {
      int u = flip ? j : i, v = flip ? i : j;
      if (pair.keep(a.q.x[u] - b.q.x[v])) {
        pair.weights[u] = 1.;
        pair.weights[3 + v] = -1.;
      }
    }
    pair.vertex(p.q, q.q, i, flip);
    unsigned domain = flip ? (7u | (8u << i)) : (56u | (1u << i));
    applyTerm(a, b, face, pair, p.weights[i] / 3., domain);
  }
  void edge(const Facet &a, const Facet &b, int face, int i, int j) {
    double s = a.weights[3 + i], t = b.weights[3 + j];
    if (!(s > 0. && t > 0.))
      return;
    int k = (i + 1) % 3, l = (j + 1) % 3;
    Distance pair(reach);
    for (int u : {i, k})
      for (int v : {j, l}) {
        auto d = a.q.x[u] - b.q.x[v];
        if (pair.keep(d)) {
          pair.weights[u] = 1.;
          pair.weights[3 + v] = -1.;
        }
        if (v == j) {
          auto e = b.q.x[j] - b.q.x[l];
          double q = -e.dot(d) / e.dot(e);
          if (q > 0. && q < 1. && pair.keep(d + e * q)) {
            pair.weights[u] = 1.;
            pair.weights[3 + j] = q - 1.;
            pair.weights[3 + l] = -q;
          }
        }
        if (u == i) {
          auto e = a.q.x[k] - a.q.x[i];
          double q = -e.dot(d) / e.dot(e);
          if (q > 0. && q < 1. && pair.keep(d + e * q)) {
            pair.weights[3 + v] = -1.;
            pair.weights[i] = 1. - q;
            pair.weights[k] = q;
          }
        }
      }
    double f, g;
    spacing::Vec hit;
    if (Distance::project(a.q.x[i] - b.q.x[j], a.q.x[k] - a.q.x[i],
                          b.q.x[j] - b.q.x[l], f, g, hit) &&
        f < 1. && g < 1. && pair.keep(hit)) {
      pair.weights[i] = 1. - f;
      pair.weights[k] = f;
      pair.weights[3 + j] = g - 1.;
      pair.weights[3 + l] = -g;
    }
    unsigned domain = (1u << i) | (1u << k) | (8u << j) | (8u << l);
    applyTerm(a, b, face, pair, (2. * s * t / (s + t)) / 3., domain);
  }
  void apply(const Facet &a, const Facet &b, int face) {
    if (self) {
      for (int i : a.id)
        for (int j : b.id)
          if (i == j)
            return;
    }
    const double r = reach;
    if (a.apart(b, r) || b.apart(a, r))
      return;
    ++tested;
    Distance result(r);
    result.search(a.q, b.q);
    if (result.d2 >= r * r)
      return;
    least = min(least, sqrt(result.d2));
    if (stiffness == 0.)
      return;
    if (!self && a.weights) {
      for (int i = 0; i < 3; i++) {
        point(a, b, face, i, false);
        point(a, b, face, i, true);
        if (a.weights[3 + i])
          for (int j = 0; j < 3; j++)
            edge(a, b, face, i, j);
      }
      return;
    }
    applyTerm(a, b, face, result,
              (2. * a.area * b.area / (a.area + b.area)) / 6., 63);
  }
  void applyTerm(const Facet &a, const Facet &b, int face, Distance &result,
                 double tributary, unsigned domain) {
    const double r = reach;
    if (result.d2 >= r * r)
      return;
    Element basis[4];
    int count = 0;
    if (!(result.d2 > 1.e-21 &&
          result.smooth(a.q, b.q, eps * eps, basis, &count, domain))) {
      energy = numeric_limits<double>::infinity();
      return;
    }
    if (result.d2 >= r * r)
      return;
    double d = sqrt(result.d2);
    smoothLeast = min(smoothLeast, d);
    // The two barycentric vectors each have squared norm at most one.
    // A finite barrier therefore implies a positive true distance.
    const double floor = std::sqrt(2.) * eps;
    if (!(d > floor)) {
      energy = numeric_limits<double>::infinity();
      return;
    }
    active++;
    double x = d - floor, rest = r - floor, gap = r - d;
    double k = stiffness * tributary;
    double logRatio = std::log(x / rest), t = gap / x;
    double first = k * gap * (2. * logRatio - t);
    double second = k * (-2. * logRatio + 4. * t + t * t);
    energy -= k * gap * gap * logRatio;
    load -= first * sqrt(result.offset.dot(result.offset)) / d;
    auto n = result.offset * (1. / d);
    // Retain the radial mode and the positive stiffness due to changes
    // in the contact point weights. The latter is critical for nearly
    // parallel faces. Omit the pure tangent and mixed terms together
    // during the positive solve. Including just one side of their
    // cancellation can create spurious resistance to sliding.
    if (output.capacity) {
      // Derivative of the minimizing material coordinates. Positive
      // rank-one terms after eliminating the free barycentric DOFs.
      double scale = sqrt(-first / d);
      for (int k = 0; k < count; ++k) {
        int row = output.next(a, b, self);
        if (row >= output.capacity)
          continue;
        for (int j = 0; j < 6; j++) {
          auto v = result.offset * basis[k].w[j];
          if (output.negative)
            v = v + basis[k].d * result.weights[j];
          v = v * scale;
          output.values[6 * row + j] = {v.x, v.y, v.z};
        }
      }
      if (output.negative)
        second -= first / d;
    }
    int row = output.capacity ? output.next(a, b, self) : 0;
    for (int j = 0; j < 6; j++) {
      int v = j < 3 ? a.id[j] : self ? b.id[j - 3] : -1;
      double w = result.weights[j];
      V direction{n.x * w, n.y * w, n.z * w};
      if (v >= 0)
        gradient[v] += direction * first;
      else if (output.skin) {
        // The rigid mandrel is not a degree of freedom, but the
        // opposite contact force acts on its actual skin triangle.
        // Keep the three barycentric force vectors for moment
        // balance and the scalar sum before vector cancellation.
        double *dest = output.skin + 12 * face + 4 * (j - 3);
        dest[0] -= direction.x * first;
        dest[1] -= direction.y * first;
        dest[2] -= direction.z * first;
        dest[3] += sqrt(direction.dot(direction)) * (-first);
      }
      if (row < output.capacity) {
        output.values[6 * row + j] = direction * sqrt(second);
        if (output.negative)
          output.negative[6 * row + j] = w * sqrt(-first / d);
      }
    }
  }
  void visit(const Facet &a, int face, const Box &box, int node) {
    auto &v = other.nodes[node];
    if (!box.overlap(v.box))
      return;
    if (v.l >= 0) {
      visit(a, face, box, v.l);
      visit(a, face, box, v.r);
      return;
    }
    for (int k = v.start; k < v.end; k++) {
      int j = other.order[k];
      if ((self && j <= face) || !box.overlap(tabs[j].box))
        continue;
      apply(a, tabs[j], j);
    }
  }
};
vector<Facet> facets(const BVH &b, const double *rest) {
  vector<Facet> z;
  z.reserve(b.f.size());
  for (size_t i = 0; i < b.f.size(); i++)
    z.emplace_back(b, i, rest);
  return z;
}
} // namespace contact3

extern "C" int shellForces(BVH *body, int nodes, V *x, int faces, F *tri,
                           const double *area, const double *parameters,
                           V *gradient, double *stats, int capacity, int *ids,
                           V *jac, double *negative, double *skin,
                           const double *clothCells, const double *skinCells) {
  using namespace contact3;
  BVH cloth(nodes, x, faces, tri);
  auto source = facets(cloth, area);
  auto targets = facets(*body, nullptr);
  if (clothCells && skinCells) {
    for (size_t j = 0; j < source.size(); j++)
      source[j].weights = clothCells + 6 * j;
    for (size_t j = 0; j < targets.size(); j++)
      targets[j].weights = skinCells + 6 * j;
  }
  Records rec{capacity, ids, jac, negative, skin};
  for (int side = 0; side < 2; ++side) {
    bool self = side == 1;
    double radius = parameters[side];
    Run query{self ? cloth : *body,
              self ? source : targets,
              self,
              radius,
              parameters[2],
              parameters[3],
              gradient + side * nodes,
              rec,
              radius};
    for (int f = 0; f < faces; ++f) {
      Box box = source[f].box;
      for (int k = 0; k < 3; k++) {
        box.lo[k] -= radius;
        box.hi[k] += radius;
      }
      query.visit(source[f], f, box, 0);
    }
    *stats++ = query.least;
    *stats++ = query.energy;
    *stats++ = query.load;
    *stats++ = query.tested;
    *stats++ = query.active;
    *stats++ = min(radius, query.smoothLeast);
  }
  return rec.rows;
}

// Area-weighted moving patch for a piecewise-constant or P1 pressure.
// Dijkstra distances along mesh edges, linearly interpolated inside
// triangles, never straight-line shortcuts between neighbouring digits.
#include <queue>
extern "C" int skinWindows(BVH *skin, const double *values, int count,
                           const double *radius, double *out) {
  const auto &x = skin->x;
  const auto &tri = skin->f;
  int n = int(x.size());
  std::vector<std::vector<std::pair<int, double>>> graph(n);
  std::vector<std::vector<int>> near(n);
  std::vector<double> area(tri.size());
  double span = 0.;
  for (size_t i = 0; i < tri.size(); i++) {
    const auto &t = tri[i];
    for (int j = 0; j < 3; j++) {
      int a = t[j], b = t[(j + 1) % 3];
      double length = (x[a] - x[b]).length();
      graph[a].push_back({b, length});
      graph[b].push_back({a, length});
      near[a].push_back(int(i));
      span = max(span, length);
    }
    area[i] = .5 * (x[t[1]] - x[t[0]]).cross(x[t[2]] - x[t[0]]).length();
    if (!(area[i] > 0.))
      return -1;
  }
  std::vector<int> done(tri.size(), -1);
  std::vector<double> dist(n);
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  std::vector<int> touched;
  const double reach = *max_element(radius, radius + count);
  for (int v = 0; v < n; v++) {
    std::fill(dist.begin(), dist.end(), 1.e80);
    touched.clear();
    dist[v] = 0.;
    heap.push({0., v});
    while (!heap.empty()) {
      auto [d, i] = heap.top();
      heap.pop();
      if (d > dist[i])
        continue;
      if (d < reach) {
        for (int j : near[i])
          if (done[j] != v) {
            done[j] = v;
            touched.push_back(j);
          }
      }
      // Every required neighbour lies within reach+one edge.
      for (auto [j, w] : graph[i])
        if (d + w <= reach + span && d + w < dist[j]) {
          dist[j] = d + w;
          heap.push({d + w, j});
        }
    }
    for (int i : touched) {
      const auto &t = tri[i];
      int seq[3] = {0, 1, 2};
      std::sort(seq, seq + 3,
                [&](int a, int b) { return dist[t[a]] < dist[t[b]]; });
      auto a = seq[0], b = seq[1], c = seq[2];
      const double low = dist[t[a]], mid = dist[t[b]], high = dist[t[c]];
      const double *q = values + 3 * i;
      for (int j = 0; j < count; j++) {
        const double r = radius[j];
        if (r <= low)
          continue;
        double measure = area[i], sum = measure * (q[0] + q[1] + q[2]) / 3.;
        if (r < high) {
          // Clip off a single triangular cap. The mean of a
          // linear field there is its mean at the three corners.
          const bool first = r < mid;
          int k = first ? a : c, l = first ? c : a;
          double u = (r - dist[t[k]]) / (mid - dist[t[k]]);
          double w = (r - dist[t[k]]) / (dist[t[l]] - dist[t[k]]);
          double fraction = area[i] * u * w;
          double part =
              fraction * (q[k] + ((q[b] - q[k]) * u + (q[l] - q[k]) * w) / 3.);
          if (first) {
            measure = fraction;
            sum = part;
          } else {
            measure -= fraction;
            sum -= part;
          }
        }
        out[2 * (v * count + j)] += measure;
        out[2 * (v * count + j) + 1] += sum;
      }
    }
  }
  return n;
}
