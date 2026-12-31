#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct P {
  double x, y, z;
  P operator+(P b) const { return {x + b.x, y + b.y, z + b.z}; }
  P operator-(P b) const { return {x - b.x, y - b.y, z - b.z}; }
  P operator*(double d) const { return {x * d, y * d, z * d}; }
};
inline P cross(P a, P b) {
  return {a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - a.y * b.x};
}
inline double dot(P a, P b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline P unit(P a) {
  return a * (1 / sqrt(dot(a, a)));
}
