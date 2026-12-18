// remove_collinear_points - a polygon without the collinear vertices of its outline
//
// A vertex of the outline is dropped if the least singular value of the matrix of its two edges is
// at most tol (the rank of the edges is below two up to tol), so with tol 0 only exactly collinear
// vertices go and the polygon is unchanged. The outline keeps at least three vertices, and keeps
// its order (docs/cora-differences.md).
//
// Syntax:
//           Polygon R = pgon.remove_collinear_points();
//           Polygon R = pgon.remove_collinear_points(tol);
//
// Inputs:
//           pgon - a polygon
//           tol - bound of the least singular value of the edges at a dropped vertex; optional,
//             default 0
//
// Outputs:
//           R - the polygon of the outline without its collinear vertices
//
// See also: compact, vertices

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   18-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polygon/removeCollinearPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A ring of the outline: its vertices as (x, y).
using Ring = std::vector<std::array<double, 2>>;

/// The least singular value of the matrix with the columns u and v.
double aux_least_singular_value(const std::array<double, 2> &u, const std::array<double, 2> &v) {
    const double det = u[0] * v[1] - u[1] * v[0];
    if (det == 0.0) {
        return 0.0;
    }
    const double s = u[0] * u[0] + u[1] * u[1] + v[0] * v[0] + v[1] * v[1];
    const double largest = std::sqrt((s + std::sqrt(std::max(0.0, s * s - 4.0 * det * det))) / 2.0);
    return std::abs(det) / largest;
}

/// The ring without the vertices whose two edges have a least singular value of at most tol; at
/// least three vertices stay.
Ring aux_without_collinear(const Ring &ring, double tol) {
    Ring kept = ring;
    for (std::size_t i = 0; i < ring.size() && kept.size() > 3; ++i) {
        // the edges at the vertex i of the ring, with the vertices still kept
        const auto at = std::find(kept.begin(), kept.end(), ring[i]);
        const std::size_t k = std::size_t(at - kept.begin()), m = kept.size();
        const auto &a = kept[(k + m - 1) % m], &b = kept[k], &c = kept[(k + 1) % m];
        const std::array<double, 2> in = {b[0] - a[0], b[1] - a[1]},
                                    out = {c[0] - b[0], c[1] - b[1]};
        if (aux_least_singular_value(in, out) <= tol) {
            kept.erase(at);
        }
    }
    return kept;
}

/// The rings of an outline (N, 2), separated by a row of NaN.
std::vector<Ring> aux_rings(const std::vector<double> &V) {
    std::vector<Ring> rings(1);
    for (std::size_t i = 0; i + 1 < V.size(); i += 2) {
        if (std::isnan(V[i])) {
            rings.emplace_back();
        } else {
            rings.back().push_back({V[i], V[i + 1]});
        }
    }
    return rings;
}

/// The rings without their collinear vertices, joined by NaN rows, as (x, y) numbers.
std::vector<double> aux_join(const std::vector<Ring> &rings, double tol) {
    std::vector<double> out;
    for (const Ring &ring : rings) {
        if (!out.empty()) {
            out.insert(out.end(), {std::nan(""), std::nan("")});
        }
        for (const std::array<double, 2> &p : aux_without_collinear(ring, tol)) {
            out.insert(out.end(), p.begin(), p.end());
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::remove_collinear_points are wrong.
void aux_check_inputs(double tol) {
    if (!(tol >= 0.0)) {
        CORA_FAIL(Error::wrong_value, "tol must be nonnegative, got " + std::to_string(tol));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Polygon Polygon::remove_collinear_points(double tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the rings of the outline
    const std::vector<Ring> rings = aux_rings(vertices().data());
    // 2. each ring without its collinear vertices, the rings joined by NaN rows
    const std::vector<double> out = aux_join(rings, tol);
    // 3. the polygon of the outline
    return Polygon(Tensor::like(like_, out, {int64_t(out.size() / 2), 2}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
