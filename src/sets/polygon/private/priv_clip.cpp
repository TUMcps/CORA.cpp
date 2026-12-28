// priv_clip - the exact geometry of convex pieces: hulls, clipping, differences, areas
//
// CORA.cpp's own, for the operations CORALean answers with interval enclosures (intersect,
// set_difference, volume, center, triangulation): a convex piece is clipped by halfplanes
// (Sutherland-Hodgman), so the results are exact up to the rounding of the crossing points. A part
// with fewer than three vertices has no area and is dropped, as polyshape drops it.
//
// Syntax:
//           Piece h = priv_hull(v);
//           Piece c = priv_clip(h, a, b);
//           double A = priv_area(h);
//
// See also: priv.h, intersect.cpp, set_difference.cpp, volume.cpp

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the clipping of convex polygons that stands for MATLAB's polyshape

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "sets/polygon/private/priv.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// (b - a) x (c - a), positive for a left turn.
double aux_cross(Point a, Point b, Point c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/// The outward normal (d1, -d0) of the edge i of a counter-clockwise polygon and its offset.
std::pair<Point, double> aux_edge(const Piece &q, std::size_t i) {
    const Point a = q[i], b = q[(i + 1) % q.size()];
    const Point n = {b[1] - a[1], a[0] - b[0]};
    return {n, n[0] * a[0] + n[1] * a[1]};
}

/// The points of pts, sorted by y then x, each once.
Piece aux_sorted_unique(const Piece &p) {
    Piece pts = p;
    std::sort(pts.begin(), pts.end(),
              [](Point a, Point b) { return a[1] < b[1] || (a[1] == b[1] && a[0] < b[0]); });
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    return pts;
}

/// Adds x to the chain hull[0..k): the points that would make a right turn or none are dropped
/// first, but not below `least` points. Returns the new length of the chain.
std::size_t aux_push(Piece &hull, std::size_t k, std::size_t least, Point x) {
    while (k >= least && aux_cross(hull[k - 2], hull[k - 1], x) <= 0) {
        --k;
    }
    hull[k++] = x;
    return k;
}

/// The lower chain of the sorted points, from the first to the last, in hull; its length.
std::size_t aux_lower_chain(const Piece &pts, Piece &hull) {
    std::size_t k = 0;
    for (const Point &x : pts) {
        k = aux_push(hull, k, 2, x);
    }
    return k;
}

/// The upper chain, from the last point back to the first, behind the lower chain of length k in
/// hull.
std::size_t aux_upper_chain(const Piece &pts, Piece &hull, std::size_t k) {
    for (std::size_t i = pts.size() - 1, lower = k + 1; i-- > 0;) {
        k = aux_push(hull, k, lower, pts[i]);
    }
    return k;
}

/// Adds to out the part of the edge c[i] -> c[i + 1] of the polygon c inside {x | a . x <= b}:
/// its start if that is inside, then the crossing point if the edge crosses the line.
void aux_clip_edge(Piece &out, const Piece &c, std::size_t i, Point a, double b) {
    const Point P = c[i], Q = c[(i + 1) % c.size()];
    const double s_p = a[0] * P[0] + a[1] * P[1] - b, s_q = a[0] * Q[0] + a[1] * Q[1] - b;
    if (s_p <= 0) {
        out.push_back(P);
    }
    // the edge crosses the line: the crossing point
    if ((s_p < 0 && s_q > 0) || (s_p > 0 && s_q < 0)) {
        const double t = s_p / (s_p - s_q);
        out.push_back({P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])});
    }
}

/// Cuts edge i of q out of `rest`: adds the part outside the edge to parts, returns the part
/// inside.
Piece aux_cut_edge(const Piece &rest, const Piece &q, std::size_t i, std::vector<Piece> &parts) {
    const auto [n, offset] = aux_edge(q, i);
    Piece outside = priv_clip(rest, {-n[0], -n[1]}, -offset);
    if (!outside.empty()) {
        parts.push_back(std::move(outside));
    }
    return priv_clip(rest, n, offset);
}


// The Overlap -------------------------------------------------------------------------------------

/// The box of a piece: x_min, y_min, x_max, y_max.
std::array<double, 4> aux_box(const Piece &p) {
    std::array<double, 4> box{p[0][0], p[0][1], p[0][0], p[0][1]};
    for (const Point &x : p) {
        box = {std::min(box[0], x[0]), std::min(box[1], x[1]), std::max(box[2], x[0]),
               std::max(box[3], x[1])};
    }
    return box;
}

/// Whether the boxes of two pieces share an area.
bool aux_boxes_meet(const std::array<double, 4> &a, const std::array<double, 4> &b) {
    return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
}

/// Whether the convex pieces r and q share an area: whether clipping r by q leaves one.
bool aux_overlap(const Piece &r, const Piece &q) {
    if (!aux_boxes_meet(aux_box(r), aux_box(q))) {
        return false;
    }
    Piece rest = r;
    for (std::size_t i = 0; i < q.size() && !rest.empty(); ++i) {
        const auto [n, offset] = aux_edge(q, i);
        rest = priv_clip(rest, n, offset);
    }
    return !rest.empty();
}

/// The part of the convex piece h that none of the convex pieces `hulls` covers.
std::vector<Piece> aux_uncovered(const Piece &h, const std::vector<Piece> &hulls) {
    std::vector<Piece> mine = {h};
    for (const Piece &q : hulls) {
        std::vector<Piece> next;
        for (const Piece &m : mine) {
            for (Piece &d : priv_minus_piece(m, q)) {
                next.push_back(std::move(d));
            }
        }
        mine = std::move(next);
    }
    return mine;
}

/// The hulls of the pieces that have an area, sorted by their left end.
std::vector<Piece> aux_hulls(const std::vector<Piece> &pieces) {
    std::vector<Piece> hulls;
    for (const Piece &p : pieces) {
        Piece h = priv_hull(p);
        if (h.size() >= 3) {
            hulls.push_back(std::move(h));
        }
    }
    // equal left ends by the points, so that the order is the same on every platform
    std::sort(hulls.begin(), hulls.end(), [](const Piece &a, const Piece &b) {
        const double x = aux_box(a)[0], y = aux_box(b)[0];
        return x < y || (x == y && a < b);
    });
    return hulls;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Hulls and clipping ----------------------------------------------------------------------------

Piece priv_hull(const Piece &p) {
    // 1. the points sorted by y then x, each once
    const Piece pts = aux_sorted_unique(p);
    // 2. fewer than three points are their own hull
    if (pts.size() < 3) {
        return pts;
    }
    // 3. room for both chains
    Piece hull(2 * pts.size());
    // 4. Andrew's monotone chain, without collinear points: the lower chain
    std::size_t k = aux_lower_chain(pts, hull);
    // 5. the upper chain, which ends in the first point again
    k = aux_upper_chain(pts, hull, k);
    // 6. the first point once
    hull.resize(k - 1);
    // 7. the hull
    return hull;
}

Piece priv_clip(const Piece &c, Point a, double b) {
    // 1. the clipped polygon
    Piece out;
    // 2. each edge adds its start, if inside, and the crossing point, if it crosses the line
    for (std::size_t i = 0; i < c.size(); ++i) {
        aux_clip_edge(out, c, i, a, b);
    }
    // 3. repeated points once
    out.erase(std::unique(out.begin(), out.end()), out.end());
    // 4. the closing point that equals the first one dropped
    while (out.size() > 1 && out.front() == out.back()) {
        out.pop_back();
    }
    // 5. no area left: nothing
    if (out.size() < 3 || priv_area(out) <= 0) {
        return {};
    }
    // 6. the clipped polygon
    return out;
}


// Differences and areas --------------------------------------------------------------------------

std::vector<Piece> priv_minus_piece(const Piece &r, const Piece &q) {
    // 1. a q without area or apart from r removes nothing, and r stays whole
    if (q.size() < 3 || !aux_overlap(r, q)) {
        return {r};
    }
    // 2. the parts, and the rest of r that the edges so far have not cut off
    std::vector<Piece> parts;
    Piece rest = r;
    // 3. outside edge i and inside the edges before it: disjoint parts
    for (std::size_t i = 0; i < q.size() && !rest.empty(); ++i) {
        rest = aux_cut_edge(rest, q, i, parts);
    }
    // 4. the parts
    return parts;
}

std::vector<Piece> priv_disjoint(const std::vector<Piece> &pieces) {
    // 1. the hulls with an area, by their left end
    std::vector<Piece> hulls = aux_hulls(pieces), parts, active;
    // 2. each adds the part that those before it miss
    for (const Piece &h : hulls) {
        // 2.a a hull that ends left of this one meets none that follows
        const double left = aux_box(h)[0];
        std::erase_if(active, [left](const Piece &q) { return aux_box(q)[2] <= left; });
        // 2.b the part of the hull that the active ones miss
        const std::vector<Piece> mine = aux_uncovered(h, active);
        // 2.c the part and the hull
        parts.insert(parts.end(), mine.begin(), mine.end());
        active.push_back(h);
    }
    // 3. the parts
    return parts;
}

double priv_area(const Piece &loop) {
    // 1. twice the area
    double twice = 0;
    // 2. the cross product of each edge's endpoints
    for (std::size_t i = 0; i < loop.size(); ++i) {
        const Point a = loop[i], b = loop[(i + 1) % loop.size()];
        twice += a[0] * b[1] - b[0] * a[1];
    }
    // 3. the area
    return twice / 2;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
