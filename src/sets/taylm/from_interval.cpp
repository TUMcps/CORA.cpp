// from_interval - the Taylor models of the coordinates of an interval
//
// Coordinate i is the model mid_i + rad_i a_i of its center and its radius, the distance to the
// farther end: one variable per coordinate. A zero center or radius adds no term.
//
// Syntax:
//           x = Taylm::from_interval(I);
//           x = Taylm::from_interval(I, max_order);
//
// Inputs:
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value
//             otherwise)
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value
//             otherwise); optional, default 6
//
// Outputs:
//           x - the n models over the n variables, a list
//
// See also: from_zonotope, evaluate

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp
// CORALean: ContSet/Conversion/Float/Operations/Basic.lean
// CORA.cpp: coracpp/taylm/from_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_order.h"
#include "sets/taylm/private/priv_unit.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::from_interval are wrong.
void aux_check_inputs(const Interval &I, int max_order) {
    priv_check_order(max_order);
    if (!(I.is_bounded().all() && !I.is_empty() && I.elem_rank() == 1 && I.inf().ndim() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must be one bounded interval"));
    }
}

/// The terms of the variable of the coordinate i of n: the center and, with the radius, the
/// linear term of the coordinate with the bounds lo and hi.
std::map<Taylm::Monomial, double> aux_coordinate_terms(double lo, double hi, int64_t n, int64_t i) {
    std::map<Taylm::Monomial, double> terms;
    // the center is rounded: the radius reaches the farther end
    const double mid = 0.5 * (lo + hi), rad = std::max(hi - mid, mid - lo);
    if (mid != 0.0) {
        terms[Taylm::Monomial(std::size_t(n), 0)] = mid;
    }
    if (rad != 0.0) {
        terms[priv_unit(n, i)] = rad;
    }
    return terms;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_interval(const Interval &I, int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I, max_order);
    }

    // 1. the bounds of the interval
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    // 2. one variable per coordinate
    const auto n = int64_t(lo.size());
    // 3. the models
    std::vector<Taylm> out;
    // 4. each coordinate is its center plus its radius times its variable
    for (int64_t i = 0; i < n; ++i) {
        Taylm t(n, max_order);
        t.terms_ = aux_coordinate_terms(lo[std::size_t(i)], hi[std::size_t(i)], n, i);
        out.push_back(std::move(t));
    }
    // 5. the models
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
