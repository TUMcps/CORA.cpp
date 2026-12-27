// priv_direction_bounds - the support function from a bound that takes one direction at a time
//
// Inputs:
//           d - the directions (..., n)
//           bound - an upper bound (a number) along one direction (n)
//
// See also: priv_direction_bounds.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA takes one direction at a time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_direction_bounds.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_direction_bounds(const Tensor &d, const std::string &type,
                             const std::function<double(const Tensor &)> &bound) {
    // 1. the directions as rows, the opposite ones for the least values
    const int64_t n = d.size(-1);
    const Tensor rows = (type == "upper" ? d : -d).reshape({d.numel() / n, n});
    // 2. room for a value per direction
    std::vector<double> values(std::size_t(rows.size(0)));
    // 3. the bound along each
    for (std::size_t k = 0; k < values.size(); ++k) {
        const double rho = bound(rows.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0));
        values[k] = type == "upper" ? rho : 0.0 - rho;
    }
    // 4. in the shape of the directions
    Shape shape = d.shape();
    shape.pop_back();
    // 5. as a tensor
    return Tensor::like(d, values, shape);
}

Interval priv_direction_ranges(const Tensor &d,
                               const std::function<double(const Tensor &)> &bound) {
    // 1. both ends
    return priv_range_of(priv_direction_bounds(d, "lower", bound),
                         priv_direction_bounds(d, "upper", bound));
}

Interval priv_range_of(const Tensor &lower, const Tensor &upper) {
    // 1. the empty set takes no value: the largest one is -Inf
    if (upper.numel() > 0 && upper.max().item() == -std::numeric_limits<double>::infinity()) {
        return Interval::empty(1);
    }
    // 2. the interval between them
    return {lower.expand_dims(-1), upper.expand_dims(-1)};
}

Tensor priv_infinite_point(const Tensor &d) {
    // 1. infinite on the side of the direction, 0 in the coordinates that do not count
    const Tensor zero = d.zeros_like();
    const Tensor inf = d.full_like(d.shape(), std::numeric_limits<double>::infinity());
    // 2. both signs
    return Tensor::where(d.greater(zero), inf, Tensor::where(d.less(zero), -inf, zero));
}

void priv_check_directions(const Tensor &d, int64_t n, const std::string &type, int splits) {
    // 1. the direction
    if (!is_vector(d, n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the direction must be a vector of the set's dimension " + std::to_string(n) +
                      ", got the shape " + shape_text(d.shape()));
    }
    // 2. the type: the range has a function of its own
    if (type != "upper" && type != "lower") {
        CORA_FAIL(Error::wrong_value,
                  "the type must be 'upper' or 'lower' (the range: support_function_range), got '" +
                      type + "'");
    }
    // 3. the halvings
    if (splits < 0) {
        CORA_FAIL(Error::wrong_value,
                  "the number of splits must be nonnegative, got " + std::to_string(splits));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
