// vertices - the corners of a zonotope of dimension 2
//
// Syntax:
//           V = Z.vertices();
//
// Inputs:
//           Z - a zonotope of dimension 2
//
// Outputs:
//           V - one polygon per batch member, counter-clockwise, without repeated points
//
// See also: project, Interval::vertices

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Daniel Heß
// CORA: contSet/@zonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The generators, in the upper half-plane by angle, are the edges of the walk from c - sum(g).
Outline aux_polygon(const double *c, const double *G, int64_t m) {
    std::vector<Point> g; // the generators (G is row-major (2, m))
    for (int64_t j = 0; j < m; ++j) {
        Point p = {G[j], G[m + j]};
        if (std::hypot(p[0], p[1]) <= numerics::kGeneratorZero) {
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
    std::sort(g.begin(), g.end(), [](const Point &a, const Point &b) {
        return std::atan2(a[1], a[0]) < std::atan2(b[1], b[0]);
    });
    // Parallel generators point the same way here and act as their sum: no repeated corners.
    std::vector<Point> merged = {g[0]};
    for (std::size_t i = 1; i < g.size(); ++i) {
        Point &last = merged.back();
        const double cross = last[0] * g[i][1] - last[1] * g[i][0];
        const double lengths = std::hypot(last[0], last[1]) * std::hypot(g[i][0], g[i][1]);
        if (std::abs(cross) <= numerics::kParallel2d * lengths) {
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

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Zonotope::vertices_impl() const {
    // 1. centers and generators as numbers
    const std::vector<double> cs = c_.data(), Gs = G_.matrix_transpose().data();
    // 2. number of generators
    const int64_t m = nr_generators();
    // 3. number of members
    const std::size_t batch = cs.size() / 2;
    // 4. outlines
    std::vector<Outline> out;
    // 5. room for one per member
    out.reserve(batch);
    // 6. the polygon of each member
    for (std::size_t b = 0; b < batch; ++b) {
        out.push_back(aux_polygon(&cs[2 * b], &Gs[static_cast<std::size_t>(2 * m) * b], m));
    }
    // 7. outlines
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
