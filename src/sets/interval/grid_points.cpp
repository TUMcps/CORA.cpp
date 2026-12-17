// grid_points - the points of a uniform grid in an interval
//
// Every coordinate i has segments_i equally spaced values from the infimum to the supremum (both
// ends included); a coordinate with one value, or of width zero, has its center. The points are
// the combinations in the order of nested loops, the first coordinate slowest. An empty interval
// has no point. An interval matrix is Error::not_supported (CORA returns one matrix of grid points
// per matrix entry).
//
// Syntax:
//           Tensor p = I.grid_points(segments);
//           Tensor p = I.grid_points(segments_per_dimension);
//
// Inputs:
//           I - an interval of dimension n, a single one
//           segments - the number of values per coordinate, positive
//           segments_per_dimension - the number of values of each coordinate (n), positive
//
// Outputs:
//           p - the grid points (N, n), one per row, N the product of the numbers of values
//
// See also: partition, rand_point

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/gridPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Grid --------------------------------------------------------------------------------------------

/// The values of each coordinate: segments_i values from lower to upper, the center for one value
/// or a width of zero.
std::vector<std::vector<double>> aux_values(const std::vector<double> &lower,
                                            const std::vector<double> &upper,
                                            const std::vector<int64_t> &segments) {
    std::vector<std::vector<double>> values(lower.size());
    for (std::size_t i = 0; i < lower.size(); ++i) {
        const int64_t count = lower[i] == upper[i] ? 1 : segments[i];
        for (int64_t k = 0; k < count; ++k) {
            values[i].push_back(count == 1 ? 0.5 * (lower[i] + upper[i])
                                           : lower[i] + (upper[i] - lower[i]) * double(k) /
                                                            double(count - 1));
        }
    }
    return values;
}

/// The combinations of the values, the first coordinate slowest, as one flat row-major list.
std::vector<double> aux_combinations(const std::vector<std::vector<double>> &values) {
    std::vector<double> flat;
    std::vector<std::size_t> index(values.size(), 0);
    while (true) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            flat.push_back(values[i][index[i]]);
        }
        std::size_t i = values.size();
        while (i > 0 && ++index[i - 1] == values[i - 1].size()) {
            index[--i] = 0;
        }
        if (i == 0) {
            return flat;
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::grid_points are wrong.
void aux_check_inputs(const Interval &self, const std::vector<int64_t> &segments) {
    if (!(self.elem_rank() == 1 && self.inf().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the grid of an interval matrix or a batch is not available"));
    }
    if (!(segments.size() == 1 || int64_t(segments.size()) == self.dim())) {
        CORA_FAIL(Error::wrong_value, "segments must be one number or one per dimension (" +
                                          std::to_string(self.dim()) + ")");
    }
    for (const int64_t s : segments) {
        if (!(s >= 1)) {
            CORA_FAIL(Error::wrong_value,
                      "the numbers of segments must be positive, got " + std::to_string(s));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor Interval::grid_points(const std::vector<int64_t> &segments) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, segments);
    }

    // 1. an empty interval has no point
    if (representsa("emptySet")) {
        return inf_.zeros_like({0, dim()});
    }
    // 2. one number of values for every coordinate
    const int64_t n = dim();
    const std::vector<int64_t> counts =
        segments.size() == 1 ? std::vector<int64_t>(std::size_t(n), segments[0]) : segments;
    // 3. the values of each coordinate, and their combinations
    const std::vector<std::vector<double>> values = aux_values(inf_.data(), sup_.data(), counts);
    const std::vector<double> flat = aux_combinations(values);
    // 4. the points as rows
    return Tensor::like(inf_, flat, {int64_t(flat.size()) / n, n});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
