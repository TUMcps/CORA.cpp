// geometry - points of the plane and of space, and the few vector operations on them
//
// A Point is (x, y), an Outline a polygon as its points in order, a Point3 (x, y, z). The plot
// module draws them, and the host algorithms of the planar and spatial sets (the polygon clipping,
// the corners of a zonotope, the outline of a union) compute with them; a set's vertices are a
// Tensor (ContSet::vertices). planar_hull, union_polygons and thin_polygon are the polygon
// algorithms that both use.
//
// Syntax:
//           double z = cross(p, q);
//           Point d = sub(p, q);
//           double len = norm(p);
//           double ip = dot(p, q);
//           double dist = segment_distance(p, a, b);
//           double signed_area = area(outline);
//           Point3 n = cross(a, b);
//           Point3 x = add(a, b, s);
//           Point3 y = scale(a, s);
//           Outline h = planar_hull(points);
//           loops = union_polygons(polygons);
//           loops = union_polygons(polygons, resolution);
//           Outline t = thin_polygon(polygon, res);
//           Outline t = thin_polygon(polygon, res, closed);
//
// Inputs:
//           p - a point of the plane
//           q - a point of the plane
//           a - a point (of the plane for segment_distance, of space otherwise)
//           b - a point (of the plane for segment_distance, of space otherwise)
//           outline - the vertices of a polygon in order
//           s - a factor; optional for add, default: 1
//           points - points of the plane, in any order, repeats allowed
//           polygons - polygons that may overlap, each a list of plane points
//           resolution - the share of the extent below which corners are dropped; optional,
//             default: numerics::kPlotResolution
//           polygon - the vertices of one polygon, plane points
//           res - the distance, per axis, below which a vertex is dropped
//           closed - whether the polygon is closed; optional, default: true
//
// Outputs:
//           z - the cross product p_x q_y - p_y q_x
//           d - the difference p - q
//           len - the Euclidean length
//           ip - the dot product
//           dist - the distance of p to the segment from a to b
//           signed_area - the area of the polygon, positive if it runs counter-clockwise
//           n - the cross product a x b
//           x - a + s b
//           y - s a
//           h - the vertices of the convex hull of the points, counter-clockwise
//           loops - the union: outer boundaries counter-clockwise, holes clockwise
//           t - the polygon without the dropped vertices; a closed one keeps at least three
//             vertices if it had them
//
// See also: cora/sets/cont_set/cont_set.h, cora/global/plot/geometry.h, cora/global/plot/figure.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA.cpp only: the host geometry of the plot module and of the planar and spatial set algorithms

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora {

/// A point of the plane, (x, y).
using Point = std::array<double, 2>;

/// A polygon outline: the vertices of one polygon in order.
using Outline = std::vector<Point>;

/// A point of space, (x, y, z).
using Point3 = std::array<double, 3>;

/// The cross product of two points of the plane, a_x b_y - a_y b_x.
inline double cross(const Point &a, const Point &b) { return a[0] * b[1] - a[1] * b[0]; }

/// The difference a - b of two points of the plane.
inline Point sub(const Point &a, const Point &b) { return {a[0] - b[0], a[1] - b[1]}; }

/// The Euclidean length of a point of the plane.
inline double norm(const Point &a) { return std::hypot(a[0], a[1]); }

/// The dot product of two points of the plane.
inline double dot(const Point &a, const Point &b) { return a[0] * b[0] + a[1] * b[1]; }

/// The distance of p to the segment ab.
inline double segment_distance(const Point &p, const Point &a, const Point &b) {
    const Point d = sub(b, a);
    const double len2 = dot(d, d);
    const double t = len2 > 0 ? std::clamp(dot(sub(p, a), d) / len2, 0.0, 1.0) : 0.0;
    return norm(sub(p, {a[0] + t * d[0], a[1] + t * d[1]}));
}

/// The signed area of a polygon: positive if it runs counter-clockwise.
inline double area(const Outline &p) {
    double a = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        a += cross(p[i], p[(i + 1) % p.size()]);
    }
    return a / 2;
}

/// The cross product a x b of two points of space.
inline Point3 cross(const Point3 &a, const Point3 &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/// The dot product of two points of space.
inline double dot(const Point3 &a, const Point3 &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// The Euclidean length of a point of space.
inline double norm(const Point3 &a) { return std::sqrt(dot(a, a)); }

/// a + s * b.
inline Point3 add(const Point3 &a, const Point3 &b, double s = 1) {
    return {a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]};
}

/// The difference a - b of two points of space.
inline Point3 sub(const Point3 &a, const Point3 &b) { return add(a, b, -1); }

/// The point a scaled by s.
inline Point3 scale(const Point3 &a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }

/// The vertices of the convex hull of the points, counter-clockwise from the least by x, then y;
/// collinear points are dropped, one or two distinct points are their own hull.
Outline planar_hull(std::vector<Point> points);

/// The union of the polygons as closed loops: outer boundaries counter-clockwise, holes
/// clockwise; corners within `resolution` of the extent are dropped first.
std::vector<Outline> union_polygons(const std::vector<Outline> &polygons, double resolution);

/// The union of the polygons at the resolution of a plot, numerics::kPlotResolution.
std::vector<Outline> union_polygons(const std::vector<Outline> &polygons);

/// The polygon without the vertices that lie within resolution (per axis) of the line through their
/// neighbors, which also removes repeated points (Douglas-Peucker). A closed polygon keeps at
/// least three vertices if it had them.
Outline thin_polygon(const Outline &polygon, Point resolution, bool closed = true);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
