// vertices - the outline of a capsule of dimension 2
//
// The outline is two half circles of 500 points each around c + g and c - g, from the angle of g
// minus a quarter turn, closed by repeating its first point. A capsule with |g| and r below
// numerics::kVerticesPoint is the single point c. One polygon per nonempty member of a batch.
//
// Syntax:
//           V = C.vertices();
//
// Inputs:
//           C - a capsule of dimension 2
//
// Outputs:
//           V - the polygons, one list of points per nonempty member
//
// See also: vertices_3d, Zonotope::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/tensor/tolerance.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The outline of one capsule, center c, generator g, radius r: two half circles around the ends of
/// the axis joined by the closing point; a point if the capsule is one.
Outline aux_outline(const Point &c, const Point &g, double r) {
    constexpr int kPoints = 500; // per half circle
    const double length = std::hypot(g[0], g[1]);
    if (length <= numerics::kVerticesPoint && r <= numerics::kVerticesPoint) {
        return {c};
    }
    // the half circle around `from` that starts at `start` and turns by half a circle
    const double angle0 = length > 0 ? std::atan2(g[1], g[0]) : 0.0;
    Outline outline;
    for (int half = 0; half < 2; ++half) {
        const double sign = half == 0 ? 1.0 : -1.0,
                     start = angle0 + (half == 0 ? -1 : 1) * std::numbers::pi / 2;
        for (int k = 0; k < kPoints; ++k) {
            const double a = start + std::numbers::pi * k / (kPoints - 1);
            outline.push_back(
                {c[0] + sign * g[0] + r * std::cos(a), c[1] + sign * g[1] + r * std::sin(a)});
        }
    }
    outline.push_back(outline.front());
    return outline;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Capsule::vertices_impl() const {
    // 1. center, generator and radius of every member as plain numbers
    const std::vector<double> cs = cc().data(), gs = gc().data(), rs = r_.data();
    // 2. which members are empty
    const std::vector<uint8_t> empty = empty_.flags(r_.shape());
    // 3. outlines
    std::vector<Outline> out;
    // 4. the outline of each nonempty member
    for (std::size_t b = 0; b < rs.size(); ++b) {
        if (empty[b]) {
            continue;
        }
        out.push_back(aux_outline({cs[2 * b], cs[2 * b + 1]}, {gs[2 * b], gs[2 * b + 1]}, rs[b]));
    }
    // 5. outlines
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
