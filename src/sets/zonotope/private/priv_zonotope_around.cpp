// priv_zonotope_around - a zonotope that encloses an interval, whatever the rounding
//
// Interval::zonotope() rounds the radius to nearest: [-1e-20, 1] becomes [0, 1], which is smaller
// than the interval, so that a proof for the zonotope is none for the interval. Here the center is
// the sum of the ends rounded up and halved, and the radius is rounded up, so that it reaches both
// ends from that center.
//
// Syntax:
//           Zonotope Z = priv_zonotope_around(I);
//
// Inputs:
//           I - interval of dimension n with finite ends, not empty, no batch
//
// Outputs:
//           Z - zonotope with a generator per axis with a radius: I is in Z
//
// See also: Interval::zonotope, Zonotope::is_intersecting

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA rounds the radius to nearest.
// CORALean: ContSet/Conversion/Float/Operations/Interval_to_Zonotope.lean
// CORA.cpp: coracpp/zonotope/around_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/directed_rounding.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center of every axis, the sum of the ends rounded up and halved; NaN if that overflows.
Tensor aux_center(const Interval &I) {
    const std::vector<double> low = I.inf().data(), high = I.sup().data();
    std::vector<double> mid;
    mid.reserve(low.size());
    for (std::size_t i = 0; i < low.size(); ++i) {
        const double m = cora::detail::add_up(low[i], high[i]) * 0.5;
        mid.push_back(std::isfinite(m) ? m : std::numeric_limits<double>::quiet_NaN());
    }
    return Tensor::like(I.inf(), mid, I.inf().shape());
}

/// The radius of every axis from the center c: it reaches both ends, rounded up to the dtype of c.
/// An axis whose center overflows has the radius NaN.
std::vector<double> aux_radius(const Interval &I, const Tensor &c) {
    const std::vector<double> mid = c.data(), low = I.inf().data(), high = I.sup().data();
    std::vector<double> r;
    r.reserve(mid.size());
    for (std::size_t i = 0; i < mid.size(); ++i) {
        r.push_back(
            std::max(cora::detail::sub_up(high[i], mid[i]), cora::detail::sub_up(mid[i], low[i])));
    }
    // a radius that the dtype rounds down moves up by a unit of its last place
    std::vector<double> stored = Tensor::like(c, r, c.shape()).data();
    for (std::size_t i = 0; i < r.size(); ++i) {
        stored[i] += stored[i] < r[i] ? stored[i] * machine_eps(c.dtype()) : 0.0;
    }
    return stored;
}

/// The generators as rows (m, n), one per axis with a radius; a NaN stays, it proves nothing.
Tensor aux_axes(const std::vector<double> &r, const Tensor &c) {
    std::vector<double> rows;
    int64_t m = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (!(r[i] <= 0)) {
            rows.resize(rows.size() + r.size(), 0.0);
            rows[std::size_t(m) * r.size() + i] = r[i];
            ++m;
        }
    }
    const Shape shape{m, int64_t(r.size())};
    return m == 0 ? c.zeros_like(shape) : Tensor::like(c, rows, shape);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_zonotope_around(const Interval &I) {
    // 1. the center, rounded up
    const Tensor c = aux_center(I);
    // 2. the radius from it, rounded up, as generators
    return {c, aux_axes(aux_radius(I, c), c)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
