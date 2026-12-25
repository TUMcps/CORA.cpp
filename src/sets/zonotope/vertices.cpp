// vertices - the vertices of a zonotope, exactly
//
// In the plane the generators, turned into the upper half-plane and sorted by angle, are the edges
// of the walk from c - sum(g), parallel ones merged: the corners counter-clockwise, each once. In
// space every pair of generators that are not parallel spans two faces, whose corners are found in
// their planes. In any other dimension the sum grows by one generator at a time and keeps only its
// extreme points (Polytope::vertices). Only generators that are zero are dropped, and in the plane
// only exactly parallel ones are merged, so that the hull misses no point of the set. The members
// of a batch with fewer vertices repeat their last (ContSet::vertices).
//
// Syntax:
//           V = Z.vertices();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           V - the vertices (batch..., p, n), counter-clockwise in the plane
//
// See also: ContSet::vertices, Polytope::vertices, Interval::vertices

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Daniel Heß
// CORA: contSet/@zonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_vertex_tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The plane ---------------------------------------------------------------------------------------

/// The sign of a_x b_y - a_y b_x in exact arithmetic: 1, 0 or -1 (Kahan's difference of products,
/// whose error is below the difference unless that is 0; no product underflows or overflows for
/// generators of ordinary size).
int aux_turn(const Point &a, const Point &b) {
    const double second = a[1] * b[0];
    const double difference = std::fma(a[0], b[1], -second) + std::fma(-a[1], b[0], second);
    return (difference > 0) - (difference < 0);
}

// The generators, in the upper half-plane by angle, are the edges of the walk from c - sum(g).
Outline aux_polygon(const double *c, const double *G, int64_t m) {
    std::vector<Point> g; // the generators (G is row-major (2, m))
    for (int64_t j = 0; j < m; ++j) {
        Point p = {G[j], G[m + j]};
        if (p[0] == 0 && p[1] == 0) {
            continue;
        }
        if (p[1] < 0 || (p[1] == 0 && p[0] < 0)) {
            p = {-p[0], -p[1]};
        }
        g.push_back(p);
    }
    if (g.empty()) {
        return {{c[0], c[1]}};
    }
    // by angle, decided exactly: a comes first if b lies to its left
    std::sort(g.begin(), g.end(),
              [](const Point &a, const Point &b) { return aux_turn(a, b) > 0; });
    // Parallel generators point the same way here and act as their sum: no repeated corners.
    std::vector<Point> merged = {g[0]};
    for (std::size_t i = 1; i < g.size(); ++i) {
        Point &last = merged.back();
        // (equal directions are neighbors in the sorted list; the sum itself may be rounded)
        if (aux_turn(g[i - 1], g[i]) == 0) {
            last = {last[0] + g[i][0], last[1] + g[i][1]};
        } else {
            merged.push_back(g[i]);
        }
    }
    g = merged;
    // a corner summed in this order: c + (s_0 g_0 + (... + (s_(h-1) g_(h-1) + 0)))
    const auto corner = [&](std::size_t stop, double before) {
        Point v = {0.0, 0.0};
        for (std::size_t j = g.size(); j-- > 0;) {
            // before `stop` the sign is `before`, after it the opposite; a flip, not a product
            const bool plus = (j < stop) == (before > 0);
            v = {(plus ? g[j][0] : -g[j][0]) + v[0], (plus ? g[j][1] : -g[j][1]) + v[1]};
        }
        return Point{c[0] + v[0], c[1] + v[1]};
    };
    // c - sum(g) + 2 sum_(j<k) g, the walk up to the corner c + sum(g), then its mirror image
    Outline out;
    for (std::size_t k = 0; k <= g.size(); ++k) {
        out.push_back(corner(k, 1.0));
    }
    for (std::size_t k = 1; k < g.size(); ++k) {
        out.push_back(corner(k, -1.0));
    }
    return out;
}


// Space -------------------------------------------------------------------------------------------

// Corners of the face with outer normal d: generators not parallel to it add with sign g'd.
void aux_face_corners(const Point3 &c, const std::vector<Point3> &g, const Point3 &d, double tol,
                      std::vector<Point3> &out) {
    Point3 base = c;
    std::vector<Point3> flat;
    for (const Point3 &k : g) {
        if (std::abs(dot(k, d)) <= tol * norm(k)) {
            flat.push_back(k);
        } else {
            base = add(base, k, dot(k, d) > 0 ? 1 : -1);
        }
    }
    const Point3 e1 = scale(flat[0], 1 / norm(flat[0]));
    const Point3 e2 = cross(d, e1);
    const double pi = std::acos(-1.0);
    std::vector<double> angles; // where a flat generator is perpendicular to u
    for (const Point3 &k : flat) {
        const double a = std::atan2(dot(k, e2), dot(k, e1)) + pi / 2;
        angles.push_back(std::fmod(a + 4 * pi, pi));
        angles.push_back(std::fmod(a + 4 * pi, pi) + pi);
    }
    std::sort(angles.begin(), angles.end());
    for (std::size_t i = 0; i < angles.size(); ++i) {
        const double next = i + 1 < angles.size() ? angles[i + 1] : angles[0] + 2 * pi;
        if (next - angles[i] < numerics::kAngleMerge) {
            continue; // parallel generators flip together
        }
        const double phi = (angles[i] + next) / 2;
        const Point3 w = add(scale(e1, std::cos(phi)), e2, std::sin(phi));
        Point3 v = base;
        for (const Point3 &k : flat) {
            v = add(v, k, dot(k, w) > 0 ? 1 : -1);
        }
        out.push_back(v);
    }
}


// Corners in space --------------------------------------------------------------------------------

// The corners of c + sum [-1, 1] g_k, without repeats.
std::vector<Point3> aux_corners(const Point3 &c, const std::vector<Point3> &g) {
    std::vector<Point3> out;
    double extent = 0;
    for (const Point3 &k : g) {
        extent = std::max(extent, norm(k));
    }
    bool found = false;
    for (std::size_t i = 0; i < g.size(); ++i) {
        for (std::size_t j = i + 1; j < g.size(); ++j) {
            Point3 d = cross(g[i], g[j]);
            const double len = norm(d);
            if (len <= numerics::kParallel3d * norm(g[i]) * norm(g[j])) {
                continue; // parallel
            }
            d = scale(d, 1 / len);
            found = true;
            aux_face_corners(c, g, d, numerics::kParallel3d, out);
            aux_face_corners(c, g, scale(d, -1), numerics::kParallel3d, out);
        }
    }
    if (!found && !g.empty()) { // all parallel: a segment
        Point3 s = {0, 0, 0};
        for (const Point3 &k : g) {
            s = add(s, k, dot(k, g[0]) > 0 ? 1 : -1);
        }
        out = {add(c, s, -1), add(c, s)};
    }
    if (g.empty()) {
        out = {c};
    }
    // Different faces share corners: keep one of each.
    std::vector<Point3> unique;
    for (const Point3 &p : out) {
        const bool seen = std::any_of(unique.begin(), unique.end(), [&](const Point3 &q) {
            return norm(sub(p, q)) <= numerics::kCornerMerge * (extent + numerics::kTiny);
        });
        if (!seen) {
            unique.push_back(p);
        }
    }
    return unique;
}


// The generators of space -------------------------------------------------------------------------

/// The nonzero generators of one member as points, G row-major (3, m).
std::vector<Point3> aux_nonzero_generators(const double *G, int64_t m) {
    std::vector<Point3> g;
    for (int64_t j = 0; j < m; ++j) {
        const Point3 p = {G[j], G[m + j], G[2 * m + j]};
        if (p != Point3{0, 0, 0}) {
            g.push_back(p);
        }
    }
    return g;
}


// Any dimension -----------------------------------------------------------------------------------

/// The corners of c + sum_j [-1, 1] g_j in any dimension, as rows: the sum grows by one generator
/// at a time and keeps only its extreme points. G is row-major (n, m).
std::vector<double> aux_corners_nd(const double *c, const double *G, int64_t n, int64_t m,
                                   const Tensor &like) {
    std::vector<double> V(c, c + n);
    for (int64_t j = 0; j < m; ++j) {
        bool zero = true;
        for (int64_t i = 0; i < n; ++i) {
            zero = zero && G[i * m + j] == 0;
        }
        if (zero) {
            continue;
        }
        // every corner so far moved by +g_j and by -g_j
        std::vector<double> W;
        W.reserve(2 * V.size());
        for (const double sign : {1.0, -1.0}) {
            for (std::size_t k = 0; k < V.size(); ++k) {
                W.push_back(V[k] + sign * G[static_cast<int64_t>(k) % n * m + j]);
            }
        }
        V = Polytope(Tensor::like(like, W, {static_cast<int64_t>(W.size()) / n, n}))
                .vertices()
                .data();
    }
    return V;
}


// One member --------------------------------------------------------------------------------------

/// The points as rows of numbers.
template <class P>
std::vector<double> aux_rows(const std::vector<P> &points) {
    std::vector<double> rows;
    for (const P &p : points) {
        rows.insert(rows.end(), p.begin(), p.end());
    }
    return rows;
}

/// The vertices of one member, center c (n) and generators G row-major (n, m), as rows.
std::vector<double> aux_member(const double *c, const double *G, int64_t n, int64_t m,
                               const Tensor &like) {
    if (n == 2) {
        return aux_rows(aux_polygon(c, G, m));
    }
    if (n == 3) {
        return aux_rows(aux_corners({c[0], c[1], c[2]}, aux_nonzero_generators(G, m)));
    }
    return aux_corners_nd(c, G, n, m, like);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::vertices_impl() const {
    // 1. centers and generators as numbers, those of a member row-major (n, m)
    const std::vector<double> cs = c_.data(), Gs = G_.matrix_transpose().data();
    // 2. the dimension and the number of generators
    const int64_t n = dim(), m = nr_generators();
    // 3. no members yet, room for all of them
    std::vector<std::vector<double>> members;
    members.reserve(cs.size() / static_cast<std::size_t>(n));
    // 4. the vertices of each member
    for (std::size_t b = 0; b < cs.size() / static_cast<std::size_t>(n); ++b) {
        members.push_back(aux_member(cs.data() + n * static_cast<int64_t>(b),
                                     Gs.data() + n * m * static_cast<int64_t>(b), n, m, c_));
    }
    // 5. one tensor, a member with fewer vertices repeating its last
    return priv_vertex_tensor(members, c_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
