// Conservative overlay of two continuously triangulated height fields.
// The pressure potential is integrated over the actual overlap, including
// edge crossings for which neither layer has a vertex in the opposite face.
// Coordinates in mm; foundation stiffness in mN/mm^3.
#include "spacing.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace overlay {
struct Point {
  double x, y;
  Point operator+(Point b) const { return {x + b.x, y + b.y}; }
  Point operator-(Point b) const { return {x - b.x, y - b.y}; }
  Point operator*(double s) const { return {s * x, s * y}; }
  double dot(Point b) const { return x * b.x + y * b.y; }
  double det(Point b) const { return x * b.y - y * b.x; }
};
struct Field {
  Point grad;
  double value;
  Point at;
  double operator()(Point p) const { return grad.dot(p - at) + value; }
};

struct Facet {
  spacing::Triangle surface;
  int index = 0;
  int id[3];
  Point p[3], lo, hi;
  double z[3];
  Field uv[3], height, level;
  double extremum;

  Field field(const double v[3]) const {
    return {uv[1].grad * (v[1] - v[0]) + uv[2].grad * (v[2] - v[0]), v[0],
            p[0]};
  }
  bool set(const double *x, const int *t, const double *thickness,
           double sign) {
    double adjusted[3];
    extremum = 1.e100;
    for (int j = 0; j < 3; j++) {
      int k = id[j] = t[j];
      p[j] = {x[3 * k], x[3 * k + 1]};
      z[j] = x[3 * k + 2];
      surface.add(j, {p[j].x, p[j].y, z[j]}, thickness[k]);
      adjusted[j] = z[j] - sign * thickness[k];
      extremum = std::min(extremum, sign * adjusted[j]);
      if (!j)
        lo = hi = p[j];
      else {
        lo.x = std::min(lo.x, p[j].x);
        lo.y = std::min(lo.y, p[j].y);
        hi.x = std::max(hi.x, p[j].x);
        hi.y = std::max(hi.y, p[j].y);
      }
    }
    Point u = p[1] - p[0], v = p[2] - p[0];
    double d = u.det(v);
    if (!(sign * d > 1.e-13))
      return false;
    uv[1] = {{v.y / d, -v.x / d}, 0., p[0]};
    uv[2] = {{-u.y / d, u.x / d}, 0., p[0]};
    uv[0] = {{(u.y - v.y) / d, (v.x - u.x) / d}, 1., p[0]};
    height = field(z);
    level = field(adjusted);
    return true;
  }

  void apply(Point centroid, double amount, double fraction, double *g) const {
    Point slope = height.grad * (1. - fraction) + level.grad * fraction;
    for (int j = 0; j < 3; j++) {
      double f = amount * uv[j](centroid);
      double *node = g + 3 * id[j];
      // Differentiation at a fixed table coordinate. Contributions
      // from moving polygon edges cancel between neighbouring pairs.
      // At the rim both offset fields have identical height, so the
      // integrand on the moving exterior boundary vanishes too.
      node[0] -= f * slope.x;
      node[1] -= f * slope.y;
      node[2] += f;
    }
  }
};
struct Polygon {
  int n = 0;
  // One triangle clipped by at most four halfspaces. In exact
  // arithmetic it has at most seven corners. Even a degenerate sign
  // sequence can add at most floor(n/2) corners at each clipping step.
  std::array<Point, 16> p{};
  void clip(Field q) {
    if (!n)
      return;
    Point a = p[n - 1];
    double l = q(a);
    int m = 0;
    std::array<Point, 16> output;
    for (int i = 0; i < n; i++) {
      Point b = p[i];
      double r = q(b);
      if ((l > 0 && r < 0) || (l < 0 && r > 0))
        output[m++] = a + (b - a) * (l / (l - r));
      if (r >= 0)
        output[m++] = b;
      a = b;
      l = r;
    }
    n = m;
    for (int j = 0; j < n; j++)
      p[j] = output[j];
  }
};

struct Integrals {
  double work = 0., normal = 0., minGap = 0., engaged = 0., area = 0.,
         peak = 0.;
  int pairs = 0;
  double ratio = 1.;
  double core = 0.;
  bool strict = false;
  int capacity = 0, rows = 0;
  int *rowVertices = nullptr;
  double *jac = nullptr;
  double radialEnergy = 0., radialFraction = 1., radialForce = 0.;
  int radialPairs = 0;
  // Optional exact curvature blocks for a second variation check.
  // Positive search rows alone are sufficient for normal iterations.
  double *curvature = nullptr, *negative = nullptr;

  // When the closest feature is an edge or the interior of a face,
  // sliding the witness also contributes *positive* curvature. Reduce
  // the squared distance over the free contact coordinates. Transform
  // the two (or fewer) columns of that reduced system together, so
  // nearly parallel features do not require a Gram matrix inverse.
  void movingWitness(const Facet &a, const Facet &b, const spacing::Distance &w,
                     double scale) {
    using spacing::Vec;
    Vec unit{};
    std::array<double, 6> prev{};
    int used = 0;
    for (int start : {0, 3}) {
      const auto &face = start ? b.surface : a.surface;
      int base = -1;
      for (int i = 0; i < 3; i++)
        if (w.weights[start + i] != 0.) {
          if (base < 0) {
            base = i;
            continue;
          }
          double dh = (start ? -1. : 1.) * (face.h[i] - face.h[base]);
          Vec tangent = face.x[i] - face.x[base] - w.offset * dh;
          std::array<double, 6> c;
          for (int j = 0; j < 6; j++)
            c[j] = -dh * w.weights[j];
          c[start + i] += 1.;
          c[start + base] -= 1.;
          if (used) {
            double m = tangent.dot(unit);
            tangent = tangent - unit * m;
            for (int j = 0; j < 6; j++)
              c[j] -= m * prev[j];
          }
          double den = tangent.dot(tangent);
          if (den < 1.e-15)
            continue;
          double inv = 1. / std::sqrt(den);
          unit = tangent * inv;
          for (int j = 0; j < 6; j++)
            prev[j] = c[j] * inv;
          used++;
          int at = rows++;
          if (at >= capacity)
            continue;
          for (int j = 0; j < 6; j++) {
            int p = at * 6 + j;
            rowVertices[p] = j < 3 ? a.id[j] : b.id[j - 3];
            Vec v = (unit * w.weights[j] + w.offset * prev[j]) * scale;
            jac[3 * p] = v.x;
            jac[3 * p + 1] = v.y;
            jac[3 * p + 2] = v.z;
          }
        }
    }
  }

  // Guard a close approach even at a steep crease where projected
  // overlap has negligible area. The same Euclidean potential and
  // parameters apply to all pairs, including the prescribed fold.
  void radial(const Facet &a, const Facet &b, double strength, double reach,
              double eps2, double *g) {
    if (strength == 0.)
      return;
    const double h =
        reach * (a.surface.h[a.surface.pivot] + b.surface.h[b.surface.pivot]);
    if (h <= 0. || a.surface.lo - b.surface.hi >= h ||
        b.surface.lo - a.surface.hi >= h || a.lo.x - b.hi.x >= h ||
        a.lo.y - b.hi.y >= h || b.lo.x - a.hi.x >= h || b.lo.y - a.hi.y >= h)
      return;
    spacing::Distance result(reach);
    result.search(a.surface, b.surface);
    if (result.d2 >= reach * reach)
      return;
    if (!(result.d2 > 1.e-20)) {
      work = std::numeric_limits<double>::infinity();
      return;
    }
    radialFraction = std::min(radialFraction, std::sqrt(result.d2));
    spacing::Element basis[4];
    int count = 0;
    if (!result.smooth(a.surface, b.surface, eps2, basis, &count)) {
      work = std::numeric_limits<double>::infinity();
      return;
    }
    if (result.d2 >= reach * reach)
      return;
    double r = std::sqrt(result.d2);
    radialPairs++;
    double d = reach / r - 1.;
    double energy = .5 * strength * d * d;
    double first = -strength * d * reach / result.d2;
    double second =
        strength * reach * (3. * reach - 2. * r) / (result.d2 * result.d2);
    if (negative)
      second -= first / r;
    radialEnergy += energy;
    work += energy;
    auto n = result.offset * (1. / r);
    if (capacity > 0) {
      double scale = std::sqrt(-first / r);
      if (eps2 == 0.)
        movingWitness(a, b, result, scale);
      for (int k = 0; k < count; k++) {
        int row = rows++;
        if (row >= capacity)
          continue;
        for (int j = 0; j < 6; j++) {
          int p = row * 6 + j;
          rowVertices[p] = j < 3 ? a.id[j] : b.id[j - 3];
          auto v =
              (basis[k].d * result.weights[j] + result.offset * basis[k].w[j]) *
              scale;
          jac[3 * p] = v.x;
          jac[3 * p + 1] = v.y;
          jac[3 * p + 2] = v.z;
        }
      }
    }
    int at = capacity > 0 ? rows++ : capacity;
    for (int j = 0; j < 6; j++) {
      int id = j < 3 ? a.id[j] : b.id[j - 3];
      double w = result.weights[j];
      double f = first * w;
      g[3 * id] += f * n.x;
      g[3 * id + 1] += f * n.y;
      g[3 * id + 2] += f * n.z;
      if (j < 3)
        radialForce -= f * n.z;
      if (at < capacity) {
        int p = at * 6 + j;
        rowVertices[p] = id;
        if (negative)
          negative[p] = w * std::sqrt(-first / r);
        double u = w * std::sqrt(second);
        jac[3 * p] = n.x * u;
        jac[3 * p + 1] = n.y * u;
        jac[3 * p + 2] = n.z * u;
      }
    }
  }

  // In the search metric, measure a relative motion. Fixed XY rows
  // stiffen a common translation of two oblique layers even though
  // it leaves the potential unchanged. If the contact region shrinks
  // to a point, use the gradient of the actual extremal gap (point on
  // face or edge crossing). Nearly parallel features use the mean.
  Point relativeSlope(const Facet &a, const Facet &b, const Polygon &poly,
                      Field indent, double fraction) {
    Point u = a.height.grad * (1. - fraction) + a.level.grad * fraction;
    Point v = b.height.grad * (1. - fraction) + b.level.grad * fraction;
    Point avg = (u + v) * .5;
    if (fraction == 1.)
      return avg;
    Point p = poly.p[0];
    for (int j = 1; j < poly.n; j++)
      if (indent(poly.p[j]) > indent(p))
        p = poly.p[j];
    int i = 0, j = 0;
    for (int k = 0; k < 3; k++) {
      if (a.uv[k](p) > 1. - 1.e-8)
        return v;
      if (b.uv[k](p) > 1. - 1.e-8)
        return u;
      if (a.uv[k](p) < a.uv[i](p))
        i = k;
      if (b.uv[k](p) < b.uv[j](p))
        j = k;
    }
    Point r = a.p[(i + 2) % 3] - a.p[(i + 1) % 3],
          s = b.p[(j + 2) % 3] - b.p[(j + 1) % 3];
    double d = r.det(s);
    if (d * d < 1.e-6 * r.dot(r) * s.dot(s))
      return avg;
    double g = r.dot(u), h = s.dot(v);
    Point slope = {(g * s.y - h * r.y) / d, (r.x * h - s.x * g) / d};
    if (slope.dot(slope) > 9. * (u.dot(u) + v.dot(v) + 1.))
      return avg;
    return slope;
  }

  // Midpoint quadrature integrates the outer product of these affine
  // rows. Only the search direction uses this approximation. The
  // objective and gradient use the original Eulerian integration.
  void tangent(const Facet &a, const Facet &b, Point p, Point slope,
               double weight, double fraction) {
    int at = rows++;
    if (at >= capacity)
      return;
    for (int side = 0; side < 2; side++) {
      const Facet &f = side ? b : a;
      if (curvature)
        slope = f.height.grad * (1. - fraction) + f.level.grad * fraction;
      double s = (side ? 1. : -1.) * weight;
      for (int j = 0; j < 3; j++) {
        int pos = at * 6 + 3 * side + j;
        rowVertices[pos] = f.id[j];
        double w = s * f.uv[j](p);
        jac[3 * pos] = -slope.x * w;
        jac[3 * pos + 1] = -slope.y * w;
        jac[3 * pos + 2] = w;
      }
    }
  }
  // At fixed XY, varying a vertex at weight phi changes the plane
  // height by phi*n.dx, n=(-slope,1). Differentiating the gradient
  // also moves phi and n. The boundary term is the jump in n across
  // an advected triangle edge. At a free pressure boundary the
  // integrand is zero. Symmetrize the remaining edge term, whose
  // antisymmetric parts cancel between adjacent faces.
  void shape(const Facet &f, const Polygon &poly, Field indent, Point centre,
             double force, double fraction, double k, double sign) {
    double *A = curvature + 81 * f.index;
    Point slope = f.height.grad * (1. - fraction) + f.level.grad * fraction;
    double n[3] = {-slope.x, -slope.y, 1.};
    double grad[3][3], mass[3];
    for (int i = 0; i < 3; i++) {
      mass[i] = sign * force * f.uv[i](centre);
      grad[i][0] = f.uv[i].grad.x;
      grad[i][1] = f.uv[i].grad.y;
      grad[i][2] = 0.;
    }
    for (int i = 0; i < 9; i++)
      for (int j = 0; j < 9; j++) {
        A[9 * i + j] -= mass[j / 3] * n[i % 3] * grad[i / 3][j % 3] +
                        mass[i / 3] * grad[j / 3][i % 3] * n[j % 3];
      }
    // Exact two-node quadrature of the cubic edge moment.
    for (int i = 0; i < poly.n; i++) {
      auto a = poly.p[i], b = poly.p[(i + 1) % poly.n], d = b - a;
      if (d.dot(d) <= 1.e-24)
        continue;
      int edge = -1;
      for (int j = 0; j < 3; j++)
        if (std::max(std::abs(f.uv[j](a)), std::abs(f.uv[j](b))) < 1.e-9) {
          edge = j;
          break;
        }
      if (edge < 0)
        continue;
      double N[3] = {d.y, -d.x, 0.};
      int l = (edge + 1) % 3, r = (edge + 2) % 3;
      for (double t : {.21132486540518712, .7886751345948129}) {
        Point x = a + d * t;
        double v = .25 * sign * k * indent(x);
        for (int j : {l, r})
          for (int h : {l, r}) {
            double u = v * f.uv[j](x) * f.uv[h](x);
            for (int m = 0; m < 3; m++)
              for (int w = 0; w < 3; w++) {
                A[9 * (3 * j + m) + 3 * h + w] +=
                    u * (n[m] * N[w] + N[m] * n[w]);
              }
          }
      }
    }
  }
  void pair(const Facet &a, const Facet &b, double k, double *g, bool full) {
    if (!full && a.extremum + b.extremum >= 0.)
      return;
    if (a.lo.x >= b.hi.x || a.lo.y >= b.hi.y || a.hi.x <= b.lo.x ||
        a.hi.y <= b.lo.y)
      return;
    Polygon poly;
    poly.n = 3;
    std::copy_n(a.p, 3, poly.p.begin());
    for (auto q : b.uv) {
      poly.clip(q);
      if (poly.n < 3)
        return;
    }
    if (full || strict) {
      pairs++;
      for (int j = 0; j < poly.n; j++) {
        auto p = poly.p[j];
        double gap = a.height(p) - b.height(p);
        double target = b.level(p) - a.level(p) + gap;
        minGap = std::min(minGap, gap);
        if (target > 1.e-8)
          ratio = std::min(ratio, gap / target);
      }
      if (strict && (minGap < -1.e-8 || ratio < core + (1. - core) / 4096.)) {
        work = std::numeric_limits<double>::infinity();
        return;
      }
    }
    if (full) {
      for (int j = 2; j < poly.n; j++) {
        area +=
            .5 *
            std::abs((poly.p[j - 1] - poly.p[0]).det(poly.p[j] - poly.p[0]));
      }
    }
    // Positive indentation is the bottom offset surface above the top.
    Field overlap{b.level.grad - a.level.grad, b.level(a.p[0]) - a.level.value,
                  a.p[0]};
    Field negativeGap{b.height.grad - a.height.grad,
                      b.height(a.p[0]) - a.height.value, a.p[0]};
    // Exact, continuous piecewise-quadratic barrier. Each additional
    // pressure acts at half the previous distance to the minimum
    // clearance, with 32x the
    // stiffness. Every active region remains a clipped polygon. No
    // vertex sampling, changing quadrature rule or moving sample set.
    double fraction = 1.;
    const auto domain = poly;
    for (int l = 0; l < (strict ? 12 : 1); l++) {
      Field indent{negativeGap.grad * (1. - fraction) + overlap.grad * fraction,
                   negativeGap.value * (1. - fraction) +
                       overlap.value * fraction,
                   a.p[0]};
      poly = domain;
      double highest = 0.;
      for (int j = 0; j < domain.n; j++)
        highest = std::max(highest, indent(domain.p[j]));
      if (highest <= 1.e-10)
        return;
      poly.clip(indent);
      if (poly.n < 3)
        return;
      if (!integrate(a, b, poly, indent, k, fraction, g))
        return;
      fraction = core + .5 * (fraction - core);
      k *= 32.;
    }
  }

  bool integrate(const Facet &a, const Facet &b, const Polygon &poly,
                 Field overlap, double k, double fraction, double *g) {
    Point slope = capacity > 0 ? relativeSlope(a, b, poly, overlap, fraction)
                               : Point{0., 0.};
    const auto o = poly.p[0];
    const double z = overlap(o);
    Point moment{0., 0.};
    double force = 0.;
    for (int i = 2; i < poly.n; i++) {
      Point u = poly.p[i - 1] - o, v = poly.p[i] - o;
      const double x = overlap(poly.p[i - 1]), y = overlap(poly.p[i]);
      const double size = .5 * std::abs(u.det(v));
      if (size < 1.e-16)
        continue;
      if (capacity > 0) {
        double weight = std::sqrt(k * size / 3.);
        tangent(a, b, o + u * .5, slope, weight, fraction);
        tangent(a, b, o + v * .5, slope, weight, fraction);
        tangent(a, b, o + (u + v) * .5, slope, weight, fraction);
      }
      const double total = z + x + y;
      // Barycentric moments integrate linear and quadratic fields
      // exactly on the clipped polygon's fan triangles.
      work += size * k / 24. * (total * total + x * x + y * y + z * z);
      if (fraction == 1.)
        engaged += size;
      force += size * k * total / 3.;
      moment = moment + (u * (total + x) + v * (total + y)) * (size * k / 12.);
      peak = std::max(peak, k * std::max({x, y, z}));
    }
    if (force <= 1.e-18)
      return false;
    normal += force;
    Point centre = o + moment * (1. / force);
    if (curvature) {
      shape(a, poly, overlap, centre, force, fraction, k, -1.);
      shape(b, poly, overlap, centre, force, fraction, k, 1.);
    }
    a.apply(centre, -force, fraction, g);
    b.apply(centre, force, fraction, g);
    return true;
  }
};
constexpr double inf = std::numeric_limits<double>::infinity();
} // namespace overlay

extern "C" double overlayContact(int n, const int *t, const double *s,
                                 const double *x, const double *thickness,
                                 double k, double *g, double *info, int full,
                                 int strict, int capacity, int *vertices,
                                 double *jac, double core, double strength,
                                 double reach, double eps, double *curvature,
                                 double *negative) {
  using namespace overlay;
  Point low{inf, inf}, high{-inf, -inf};
  std::vector<Facet> facets(n);
  if (!strict)
    strength = 0.;
  double pad = 0.;
  for (int i = 0; i < n; i++) {
    auto &a = facets[i];
    a.index = i;
    if (!a.set(x, t + 3 * i, thickness, s[i]))
      return inf;
    if (strength > 0.)
      pad = std::max(pad, 2. * reach * a.surface.h[a.surface.pivot]);
    low.x = std::min(low.x, a.lo.x);
    low.y = std::min(low.y, a.lo.y);
    high.x = std::max(high.x, a.hi.x);
    high.y = std::max(high.y, a.hi.y);
  }
  // This grid only prunes disjoint boxes. The intersections themselves
  // are analytic and do not depend on pixel sampling or grid pitch.
  const double step =
      std::max({(high.x - low.x) / 300., (high.y - low.y) / 300., 10.});
  auto col = [&](double v) { return (int)((v - low.x) / step); };
  auto row = [&](double v) { return (int)((v - low.y) / step); };
  int width = 1 + col(high.x);
  int height = 1 + row(high.y);
  std::vector<std::vector<int>> buckets(width * height);
  std::vector<int> used(n, -1);
  for (int i = 0; i < n; i++)
    if (s[i] < 0.) {
      auto &b = facets[i];
      for (int y = row(b.lo.y); y <= row(b.hi.y); y++)
        for (int q = col(b.lo.x); q <= col(b.hi.x); q++)
          buckets[y * width + q].push_back(i);
    }
  Integrals values;
  values.strict = strict != 0;
  values.core = core;
  values.capacity = capacity;
  values.rowVertices = vertices;
  values.jac = jac;
  values.curvature = curvature;
  values.negative = negative;
  values.radialFraction = reach;
  for (int i = 0; i < n; i++)
    if (s[i] > 0.) {
      auto &a = facets[i];
      for (int y = std::max(0, row(a.lo.y - pad));
           y <= std::min(height - 1, row(a.hi.y + pad)); y++)
        for (int q = std::max(0, col(a.lo.x - pad));
             q <= std::min(width - 1, col(a.hi.x + pad)); q++) {
          for (int j : buckets[y * width + q])
            if (used[j] != i) {
              used[j] = i;
              values.pair(a, facets[j], k, g, full);
              if (!std::isfinite(values.work))
                return inf;
              values.radial(a, facets[j], strength, reach, eps * eps, g);
              if (!std::isfinite(values.work))
                return inf;
            }
        }
    }
  info[0] = values.work;
  info[1] = values.normal;
  info[2] = values.minGap;
  info[3] = values.engaged;
  info[4] = values.area;
  info[5] = values.peak;
  info[6] = values.pairs;
  info[7] = values.ratio;
  info[8] = values.rows;
  info[9] = values.radialEnergy;
  info[10] = values.radialFraction;
  info[11] = values.radialPairs;
  info[12] = values.radialForce;
  return values.work;
}

// Warm-start only. For a *fixed* XY projection, use dual coordinate
// descent to separate the two height fields with minimal squared change.
// Repeated indices are legal where a rim vertex occurs on both sides.
extern "C" int liftDiscs(int count, int sweeps, const int *ids, const double *a,
                         const double *b, const double *mass, double *z,
                         double tol) {
  std::vector<double> dual(count), inv(count);
  for (int i = 0; i < count; i++) {
    double d = 0.;
    for (int j = 4 * i; j < 4 * i + 4; j++) {
      d += a[j] * a[j] / mass[ids[j]];
      for (int k = 4 * i; k < j; k++)
        if (ids[k] == ids[j])
          d += 2. * a[j] * a[k] / mass[ids[j]];
    }
    if (d > 0.)
      inv[i] = 1. / d;
  }
  for (int k = 0; k < sweeps; k++) {
    double err = 0.;
    for (int i = 0; i < count; i++) {
      double gap = b[i];
      for (int j = 4 * i; j < 4 * i + 4; j++)
        gap -= a[j] * z[ids[j]];
      if (gap <= 0. && dual[i] == 0.)
        continue;
      double move = std::max(-dual[i], gap * inv[i]);
      for (int j = 4 * i; j < 4 * i + 4; j++)
        z[ids[j]] += move * a[j] / mass[ids[j]];
      dual[i] += move;
      err = std::max(err, gap);
    }
    if (err < tol)
      return k + 1;
  }
  return sweeps;
}

// Supply untrusted candidate witnesses. The Python checker chooses
// the pairs independently and verifies both bounds with dot products.
extern "C" int radialWitnesses(int count, const int *ids, const double *x,
                               const double *h, double *out, double eps) {
  for (int i = 0; i < count; i++) {
    spacing::Triangle a, b;
    for (int j = 0; j < 6; j++) {
      int k = ids[6 * i + j];
      (j < 3 ? a : b).add(j % 3, {x[3 * k], x[3 * k + 1], x[3 * k + 2]}, h[k]);
    }
    spacing::Distance test(std::numeric_limits<double>::infinity());
    test.search(a, b);
    if (!test.smooth(a, b, eps * eps))
      return i;
    std::copy(test.weights.begin(), test.weights.end(), out + 6 * i);
  }
  return count;
}
