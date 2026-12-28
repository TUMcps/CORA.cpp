// assign - an interval with some entries replaced
//
// A copy with the entries (of a vector), or the rows (axis -2) or columns (axis -1) of an
// interval matrix, at the indices replaced by those of `values`; the interval itself stays. A point
// is the interval [p, p].
//
// Syntax:
//           Interval J = I.assign(indices, values);
//           Interval J = I.assign(indices, values, axis);
//
// Inputs:
//           I - an interval
//           indices - the positions, 0-based, each once
//           values - an interval of the shape of I with indices.size() entries on the axis
//           axis - the element axis, counted from the end; optional, default -1
//
// Outputs:
//           J - the new interval
//
// Guarantee: exact
//
// See also: take

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/subsasgn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_check_entries.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the values have the shape of I with one entry per index, and no index repeats.
void aux_check_values(const Interval &I, const std::vector<int64_t> &indices,
                      const Interval &values, int axis) {
    priv_check_entries(I, indices, axis);
    Shape expected = I.inf().shape();
    expected[std::size_t(I.inf().ndim() + axis)] = int64_t(indices.size());
    const bool shapes = values.elem_rank() == I.elem_rank() && values.inf().shape() == expected;
    if (!shapes) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the values need one entry per index along the axis and else the shape of I");
    }
    for (std::size_t i = 0; i < indices.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (!(indices[i] != indices[j])) {
                CORA_FAIL(Error::wrong_value, "each index may stand once");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::assign(const std::vector<int64_t> &indices, const Interval &values,
                          int axis) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_values(*this, indices, values, axis);
    }

    // 1. the positions in the old entries followed by the new ones
    const int a = int(inf_.ndim()) + axis;
    const int64_t n = inf_.size(axis);
    std::vector<int64_t> order(static_cast<std::size_t>(n));
    // 2. every entry at its own position
    std::iota(order.begin(), order.end(), int64_t(0));
    // 3. the replaced positions point into the values
    for (std::size_t k = 0; k < indices.size(); ++k) {
        // the value k replaces the entry
        order[std::size_t(indices[k])] = n + int64_t(k);
    }
    // 4. picked from both, for each bound
    return with(Tensor::concat({inf_, values.inf()}, a).take(order, a),
                Tensor::concat({sup_, values.sup()}, a).take(order, a));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
