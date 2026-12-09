// geometry - thinning of polygons, faces of a convex hull, and the corner of a legend
//
// thin_polygon scales the vertices by the resolution and keeps those that Douglas-Peucker needs for
// a distance of 1; a polygon of fewer than three (open) or four (closed) vertices, and a closed one
// that would keep fewer than three, stays as it is. hull_faces grows the hull from a start
// tetrahedron, merges coplanar triangles into one face, and returns a point, a segment or a flat
// set as one face. legend_corner picks, of the four corners, the first one where a legend of size w
// x h covers the least area of the intervals of unit_boxes. union_polygons is in polygon_union.cpp.
//
// Syntax:
//           p = thin_polygon(polygon, resolution);
//           p = thin_polygon(polygon, resolution, closed);
//           faces = hull_faces(points);
//           boxes = unit_boxes(layers, x0, x1, y0, y1);
//           corner = legend_corner(boxes, w, h);
//
// Inputs:
//           polygon - the vertices of one polygon, plane points
//           resolution - the distance, per axis, below which a vertex is dropped
//           closed - whether the polygon is closed (default true)
//           points - points in space
//           layers - the polygons of each layer of a figure
//           x0 - the lower limit of the x axis
//           x1 - the upper limit of the x axis
//           y0 - the lower limit of the y axis
//           y1 - the upper limit of the y axis
//           boxes - the intervals {x0, x1, y0, y1} of the drawn polygons in the unit square of the
//             axes
//           w - the width of the legend in the unit square
//           h - the height of the legend in the unit square
//
// Outputs:
//           p - the polygon without the dropped vertices
//           faces - the faces of the hull, each a polygon seen counter-clockwise from outside
//           boxes - the interval {x0, x1, y0, y1} of every non-empty polygon, in units of the axes
//           corner - 0 upper right, 1 upper left, 2 lower left, 3 lower right
//
// See also: cora/global/plot/geometry.h, cora/global/plot/figure.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the polygons of a plot; MATLAB's plotting and polyshape do this in CORA.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/geometry.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/tensor/tolerance.h"
#include "global/vec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Douglas-Peucker ---------------------------------------------------------------------------------

// Marks in `keep` the points of idx (indices into pts, the first and last kept) that stay.
void aux_simplify(const std::vector<Point> &pts, const std::vector<std::size_t> &idx,
                  std::vector<bool> &keep) {
    std::vector<std::pair<std::size_t, std::size_t>> stack = {{0, idx.size() - 1}};
    keep[idx.front()] = keep[idx.back()] = true;
    while (!stack.empty()) {
        const auto [lo, hi] = stack.back();
        stack.pop_back();
        // The point farthest from the chord, if it is beyond the tolerance, splits the chain.
        double worst = 1.0; // the tolerance is 1 in the scaled coordinates
        std::size_t at = 0;
        for (std::size_t k = lo + 1; k < hi; ++k) {
            const double dist = segment_distance(pts[idx[k]], pts[idx[lo]], pts[idx[hi]]);
            if (dist > worst) {
                worst = dist;
                at = k;
            }
        }
        if (at == 0) {
            continue;
        }
        keep[idx[at]] = true;
        stack.emplace_back(lo, at);
        stack.emplace_back(at, hi);
    }
}


// The faces of a convex hull ---------------------------------------------------------------------

struct Triangle {
    std::size_t a, b, c;
    Point3 n; // outward unit normal
    double d; // n'x = d on the plane
    bool alive = true;
};

Triangle aux_triangle(const std::vector<Point3> &p, std::size_t a, std::size_t b, std::size_t c,
                      const Point3 &inside) {
    Point3 n = cross(sub(p[b], p[a]), sub(p[c], p[a]));
    n = scale(n, 1 / norm(n));
    if (dot(n, sub(inside, p[a])) > 0) { // the normal must point away from the inside
        std::swap(b, c);
        n = scale(n, -1);
    }
    return {a, b, c, n, dot(n, p[a])};
}

// The index of the point farthest from the measure `far`, and that distance.
template <class F>
std::pair<std::size_t, double> aux_farthest(std::size_t count, F far) {
    std::size_t best = 0;
    double value = -1;
    for (std::size_t i = 0; i < count; ++i) {
        if (const double v = far(i); v > value) {
            value = v;
            best = i;
        }
    }
    return {best, value};
}

// The corners of the planar point set (plane through o, normal n): the monotone chain.
std::vector<Point3> aux_planar_hull(const std::vector<Point3> &pts, const Point3 &o,
                                    const Point3 &n, const Point3 &e1, double eps) {
    const Point3 e2 = cross(n, e1);
    std::vector<std::pair<Point, Point3>> q;
    q.reserve(pts.size());
    for (const Point3 &p : pts) {
        q.push_back({{dot(sub(p, o), e1), dot(sub(p, o), e2)}, p});
    }
    std::sort(q.begin(), q.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
    std::vector<std::pair<Point, Point3>> h(2 * q.size());
    std::size_t k = 0;
    auto turn = [&](std::size_t i, std::size_t j, const Point &c) {
        const Point ab = sub(h[j].first, h[i].first);
        return cross(ab, sub(c, h[i].first)) - eps * norm(ab); // positive: a left turn
    };
    for (auto &i : q) { // lower chain
        while (k >= 2 && turn(k - 2, k - 1, i.first) <= 0) {
            --k;
        }
        h[k++] = i;
    }
    for (std::size_t i = q.size() - 1, t = k + 1; i > 0; --i) { // upper chain
        while (k >= t && turn(k - 2, k - 1, q[i - 1].first) <= 0) {
            --k;
        }
        h[k++] = q[i - 1];
    }
    std::vector<Point3> out;
    for (std::size_t i = 0; i + 1 < k; ++i) {
        out.push_back(h[i].second);
    }
    return out;
}

// The vertices of the triangles of one plane as a polygon, counter-clockwise from outside.
std::vector<Point3> aux_merge(const std::vector<Point3> &p, const std::vector<Triangle> &tris,
                              const std::vector<std::size_t> &group, double eps) {
    std::vector<Point3> pts;
    std::vector<std::size_t> ids;
    for (std::size_t t : group) {
        for (std::size_t v : {tris[t].a, tris[t].b, tris[t].c}) {
            if (std::find(ids.begin(), ids.end(), v) == ids.end()) {
                ids.push_back(v);
                pts.push_back(p[v]);
            }
        }
    }
    const Triangle &first = tris[group[0]];
    const Point3 e1 = scale(sub(p[first.b], p[first.a]), 1 / norm(sub(p[first.b], p[first.a])));
    return aux_planar_hull(pts, p[first.a], first.n, e1, eps);
}


// The steps of the hull ---------------------------------------------------------------------------

using Faces = std::vector<std::vector<Point3>>;

// The tolerance of the hull: a share of the largest extent of the points.
double aux_hull_tolerance(const std::vector<Point3> &p) {
    Point3 lo = p[0], hi = p[0];
    for (const Point3 &v : p) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], v[k]);
            hi[k] = std::max(hi[k], v[k]);
        }
    }
    return numerics::kHullExtent *
           std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], numerics::kTiny});
}

// The tetrahedron the hull grows from: four point indices and a point inside.
struct Simplex {
    std::size_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    Point3 inside{};
};

// A tetrahedron of the points (a point, a segment or a planar set is its own hull).
std::optional<Faces> aux_simplex(const std::vector<Point3> &p, double eps, Simplex &s) {
    const std::size_t i0 = 0;
    const auto [i1, d1] =
        aux_farthest(p.size(), [&](std::size_t i) { return norm(sub(p[i], p[i0])); });
    if (d1 <= eps) {
        return Faces{{p[i0]}};
    }
    const Point3 u = scale(sub(p[i1], p[i0]), 1 / d1);
    const auto [i2, d2] =
        aux_farthest(p.size(), [&](std::size_t i) { return norm(cross(u, sub(p[i], p[i0]))); });
    if (d2 <= eps) { // a segment: the ends along u
        const auto lowest =
            aux_farthest(p.size(), [&](std::size_t i) { return -dot(u, sub(p[i], p[i0])); });
        const auto highest =
            aux_farthest(p.size(), [&](std::size_t i) { return dot(u, sub(p[i], p[i0])); });
        return Faces{{p[lowest.first], p[highest.first]}};
    }
    Point3 n = cross(u, sub(p[i2], p[i0]));
    n = scale(n, 1 / norm(n));
    const auto [i3, d3] =
        aux_farthest(p.size(), [&](std::size_t i) { return std::abs(dot(n, sub(p[i], p[i0]))); });
    if (d3 <= eps) {
        return Faces{aux_planar_hull(p, p[i0], n, u, eps)};
    }
    s = {i0, i1, i2, i3, scale(add(add(p[i0], p[i1]), add(p[i2], p[i3])), 0.25)};
    return std::nullopt;
}

// The triangles of the hull: a point above faces replaces them by the cone to the horizon.
std::vector<Triangle> aux_grow(const std::vector<Point3> &p, const Simplex &s, double eps) {
    const auto [i0, i1, i2, i3, inside] = s;
    // the simplex first, then each other point
    std::vector<Triangle> tris = {
        aux_triangle(p, i0, i1, i2, inside), aux_triangle(p, i0, i1, i3, inside),
        aux_triangle(p, i0, i2, i3, inside), aux_triangle(p, i1, i2, i3, inside)};
    for (std::size_t k = 0; k < p.size(); ++k) {
        if (k == i0 || k == i1 || k == i2 || k == i3) {
            continue;
        }
        std::vector<std::size_t> visible;
        for (std::size_t t = 0; t < tris.size(); ++t) {
            if (tris[t].alive && dot(tris[t].n, p[k]) - tris[t].d > eps) {
                visible.push_back(t);
            }
        }
        // a point is visible if it lies above a face
        if (visible.empty()) {
            continue;
        }
        // the edges of the visible part whose neighbor across is not visible form the horizon
        std::vector<std::pair<std::size_t, std::size_t>> edges;
        for (std::size_t t : visible) {
            for (const auto &e :
                 {std::make_pair(tris[t].a, tris[t].b), std::make_pair(tris[t].b, tris[t].c),
                  std::make_pair(tris[t].c, tris[t].a)}) {
                edges.push_back(e);
            }
        }
        for (std::size_t t : visible) {
            tris[t].alive = false;
        }
        for (const auto &[a, b] : edges) {
            const bool twin =
                std::find(edges.begin(), edges.end(), std::make_pair(b, a)) != edges.end();
            if (!twin) {
                tris.push_back(aux_triangle(p, a, b, k, inside));
            }
        }
    }
    return tris;
}

// The triangles of one plane are merged into one face.
Faces aux_faces(const std::vector<Point3> &p, const std::vector<Triangle> &tris, double eps) {
    Faces faces;
    std::vector<bool> done(tris.size(), false);
    for (std::size_t t = 0; t < tris.size(); ++t) {
        if (!tris[t].alive || done[t]) {
            continue;
        }
        std::vector<std::size_t> group = {t};
        for (std::size_t s = t + 1; s < tris.size(); ++s) {
            if (tris[s].alive && !done[s] && dot(tris[t].n, tris[s].n) > 1 - numerics::kCoplanar &&
                std::abs(tris[t].d - tris[s].d) <= 10 * eps) {
                group.push_back(s);
            }
        }
        for (std::size_t s : group) {
            done[s] = true;
        }
        faces.push_back(aux_merge(p, tris, group, eps));
    }
    return faces;
}


// Thinning ----------------------------------------------------------------------------------------

// The points in units of the resolution.
std::vector<Point> aux_scaled(const Outline &polygon, const Point &resolution) {
    std::vector<Point> pts;
    for (const Point &p : polygon) {
        pts.push_back({p[0] / std::max(resolution[0], numerics::kTiny),
                       p[1] / std::max(resolution[1], numerics::kTiny)});
    }
    return pts;
}

/// Which points stay: an open chain is simplified, a loop is split at two far apart points into two
/// chains. Empty if the loop is smaller than the tolerance.
std::vector<bool> aux_kept(const std::vector<Point> &pts, bool closed) {
    const std::size_t n = pts.size();
    std::vector<bool> keep(n, false);
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    if (!closed) {
        aux_simplify(pts, idx, keep);
        return keep;
    }
    const auto far = aux_farthest(n, [&](std::size_t i) { return norm(sub(pts[i], pts[0])); });
    if (far.second <= 1.0) {
        return {};
    }
    const std::vector<std::size_t> first(idx.begin(), idx.begin() + far.first + 1);
    std::vector<std::size_t> second(idx.begin() + far.first, idx.end());
    second.push_back(0);
    aux_simplify(pts, first, keep);
    aux_simplify(pts, second, keep);
    return keep;
}

// The points of the polygon that are kept.
Outline aux_select(const Outline &polygon, const std::vector<bool> &keep) {
    Outline out;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        if (keep[i]) {
            out.push_back(polygon[i]);
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Thinning ----------------------------------------------------------------------------------------

Outline thin_polygon(const Outline &polygon, Point resolution, bool closed) {
    // 1. the number of points
    const std::size_t n = polygon.size();
    // 2. too few points to thin
    if (n < (closed ? 4u : 3u)) {
        return polygon;
    }
    // 3. the points in units of the resolution, so that the limit is 1
    const std::vector<Point> pts = aux_scaled(polygon, resolution);
    // 4. the points that stay
    const std::vector<bool> keep = aux_kept(pts, closed);
    // 5. a loop that is small in all directions stays as it is
    if (keep.empty()) {
        return polygon;
    }
    // 6. the kept points
    const Outline out = aux_select(polygon, keep);
    // 7. a loop of fewer than three points stays as it is
    return closed && out.size() < 3 ? polygon : out;
}

std::vector<std::vector<Point3>> hull_faces(const std::vector<Point3> &p) {
    // 1. no points, no faces
    if (p.empty()) {
        return {};
    }
    // 2. the tolerance is a share of the extent
    const double eps = aux_hull_tolerance(p);
    // 3. the corners of a start tetrahedron
    Simplex simplex;
    // 4. a point, a segment or a planar set is its own hull
    if (const std::optional<Faces> flat = aux_simplex(p, eps, simplex)) {
        return *flat;
    }
    // 5. the triangles of the hull, merged into one face per plane
    return aux_faces(p, aux_grow(p, simplex, eps), eps);
}

std::vector<std::array<double, 4>> unit_boxes(const std::vector<std::vector<Outline>> &layers,
                                              double x0, double x1, double y0, double y1) {
    // 1. the intervals
    std::vector<std::array<double, 4>> boxes;
    // 2. the interval enclosure of each polygon, in units of the axes
    for (const std::vector<Outline> &polygons : layers) {
        for (const Outline &p : polygons) {
            if (p.empty()) {
                continue;
            }
            std::array<double, 4> b = {1e300, -1e300, 1e300, -1e300};
            for (const Point &q : p) {
                const double u = (q[0] - x0) / (x1 - x0), v = (q[1] - y0) / (y1 - y0);
                b = {std::min(b[0], u), std::max(b[1], u), std::min(b[2], v), std::max(b[3], v)};
            }
            boxes.push_back(b);
        }
    }
    // 3. result
    return boxes;
}

int legend_corner(const std::vector<std::array<double, 4>> &boxes, double w, double h) {
    // 1. the corners where the legend fits
    const std::array<std::array<double, 2>, 4> corners = {
        {{1 - w, 1 - h}, {0, 1 - h}, {0, 0}, {1 - w, 0}}};
    // 2. the least area covered so far
    double best = 1e300;
    // 3. the corner that covers it
    int pick = 0;
    // 4. the area of the intervals under the legend at each corner; the first least one wins
    for (int k = 0; k < 4; ++k) {
        const auto &c = corners[static_cast<std::size_t>(k)];
        double covered = 0;
        for (const auto &b : boxes) {
            covered += std::max(0.0, std::min(c[0] + w, b[1]) - std::max(c[0], b[0])) *
                       std::max(0.0, std::min(c[1] + h, b[3]) - std::max(c[1], b[2]));
        }
        if (covered < best) {
            best = covered;
            pick = k;
        }
    }
    // 5. result
    return pick;
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
