// vertices_3d - the corners of a zonotope of dimension 3
//
// A flat zonotope gives its polygon, a segment its two ends, a point itself.
//
// Syntax:
//           V = Z.vertices_3d();
//
// Inputs:
//           Z - a zonotope of dimension 3
//
// Outputs:
//           V - one list of corners per batch member
//
// See also: vertices, Interval::vertices_3d

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Daniel Heß
// CORA: contSet/@zonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/geometry.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Faces -------------------------------------------------------------------------------------------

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


// Corners -----------------------------------------------------------------------------------------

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


// Steps -------------------------------------------------------------------------------------------

/// The nonzero generators of one member as points, G row-major (3, m).
std::vector<Point3> aux_nonzero_generators(const double *G, int64_t m) {
    std::vector<Point3> g;
    for (int64_t j = 0; j < m; ++j) {
        const Point3 p = {G[j], G[m + j], G[2 * m + j]};
        if (cora::norm(p) > numerics::kGeneratorZero) {
            g.push_back(p);
        }
    }
    return g;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Zonotope::vertices_3d_impl() const {
    // 1. centers and generators as numbers
    const std::vector<double> cs = c_.data(), Gs = G_.matrix_transpose().data();
    // 2. number of generators
    const int64_t m = nr_generators();
    // 3. number of members
    const std::size_t batch = cs.size() / 3;
    // 4. point sets
    std::vector<std::vector<Point3>> out;
    // 5. the corners of each member, from its nonzero generators (row-major (3, m))
    for (std::size_t b = 0; b < batch; ++b) {
        const std::vector<Point3> g =
            aux_nonzero_generators(&Gs[static_cast<std::size_t>(3 * m) * b], m);
        out.push_back(aux_corners({cs[3 * b], cs[3 * b + 1], cs[3 * b + 2]}, g));
    }
    // 6. point sets
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
