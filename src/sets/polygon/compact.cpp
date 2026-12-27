// compact - a polygon with fewer vertices
//
// The polygon enlarged by tol (expand_boundaries), then without the vertices that lie within tol
// of the line kept by Douglas-Peucker (method "douglasPeucker"), without the collinear and
// repeated ones ("simplify"), or both ("all", the default). Douglas-Peucker runs ring by ring, from
// the first vertex of a ring to its last; CORA runs it over all rings at once
// (docs/cora-differences.md). The result differs from the polygon by about tol and may cut into it.
//
// Syntax:
//           Set R = pgon.compact();
//           Set R = pgon.compact(method);
//           Set R = pgon.compact(method, tol);
//
// Inputs:
//           pgon - a polygon
//           method - "all" (default), "simplify" or "douglasPeucker"
//           tol - a distance; optional, default 0.01
//
// Outputs:
//           R - the polygon with fewer vertices
//
// See also: remove_collinear_points

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"
#include "sets/polygon/private/priv.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The distance of p from the line through a and b (from a where they coincide).
double aux_distance(const std::array<double, 2> &p, const std::array<double, 2> &a,
                    const std::array<double, 2> &b) {
    const double dx = b[0] - a[0], dy = b[1] - a[1], length = std::hypot(dx, dy);
    if (length == 0.0) {
        return std::hypot(p[0] - a[0], p[1] - a[1]);
    }
    return std::abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length;
}

/// Douglas-Peucker: appends to `out` the points of ring[first, last) that stay.
void aux_thin(const Ring &ring, std::size_t first, std::size_t last, double tol, Ring &out) {
    double largest = 0.0;
    std::size_t index = first;
    for (std::size_t i = first + 1; i < last; ++i) {
        const double d = aux_distance(ring[i], ring[first], ring[last]);
        if (d > largest) {
            largest = d;
            index = i;
        }
    }
    if (largest > tol) {
        aux_thin(ring, first, index, tol, out);
        aux_thin(ring, index, last, tol, out);
    } else {
        out.push_back(ring[first]);
    }
}

/// Every ring thinned, the rings joined by NaN rows; a ring keeps at least three vertices.
Polygon aux_douglas_peucker(const Polygon &pgon, double tol) {
    std::vector<double> numbers;
    for (const Ring &ring : priv_rings(pgon.vertices().data())) {
        if (ring.empty()) {
            continue;
        }
        Ring kept;
        aux_thin(ring, 0, ring.size() - 1, tol, kept);
        kept.push_back(ring.back());
        if (kept.size() < 3) {
            kept = ring;
        }
        if (!numbers.empty()) {
            numbers.insert(numbers.end(), {std::nan(""), std::nan("")});
        }
        for (const std::array<double, 2> &p : kept) {
            numbers.insert(numbers.end(), p.begin(), p.end());
        }
    }
    return numbers.empty()
               ? pgon
               : Polygon(Tensor::like(pgon.like(), numbers, {int64_t(numbers.size() / 2), 2}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<std::string>> Polygon::compact_methods_impl() const {
    // 1. CORA's methods
    return std::vector<std::string>{"all", "simplify", "douglasPeucker"};
}

Set Polygon::compact_impl(const std::optional<std::string> &method, Tol tol) const {
    // 1. CORA's default distance
    const double distance = tol ? *tol : numerics::kPolygonCompact;
    // 2. enlarged by it first
    Polygon result = expand_boundaries(distance);
    const std::string name = method.value_or("all");
    // 3. Douglas-Peucker
    if (name != "simplify") {
        result = aux_douglas_peucker(result, distance);
    }
    // 4. collinear and repeated vertices
    return name != "douglasPeucker" ? result.remove_collinear_points() : result;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
