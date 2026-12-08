// generate_random_matrix - a random interval matrix
//
// The center C and the radius R are given or drawn; the interval matrix is [C - R, C + R]. The size
// is the given one, else that of the center or of the radius, else random in 1..10 for the rows and
// the columns each.
//
// Syntax:
//           A = Interval::generate_random_matrix(rng);
//           A = Interval::generate_random_matrix(rng, dimension);
//           A = Interval::generate_random_matrix(rng, dimension, center);
//           A = Interval::generate_random_matrix(rng, dimension, center, max_radius);
//
// Inputs:
//           rng - the random number generator; its seed makes the result repeatable
//           dimension - the size {rows, cols}, both at least 1 (Error::wrong_value); optional,
//             default: that of center or max_radius, else random
//           center - the center C (rows, cols); optional, default: 10 times a standard normal per
//             entry
//           max_radius - the radius R (rows, cols), or one number for all entries, nonnegative
//             (Error::wrong_value); optional, default: 10 times a uniform number in [0, 1] per
//             entry; a center and a radius of different shapes are
//             Error::wrong_input_in_constructor
//
// Outputs:
//           A - the interval matrix with bounds (rows, cols)
//
// See also: generate_random, from_center_delta

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: matrixSet/@intervalMatrix/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random rows x cols matrix: scale * N(0, 1), or scale * U[0, 1].
CORA_FROM_NUMBERS Tensor aux_random(Rng &rng, int64_t rows, int64_t cols, double scale,
                                    bool normal) {
    std::vector<double> values(rows * cols);
    if (normal) {
        rng.normal(values.data(), values.size(), scale);
    } else {
        rng.uniform(values.data(), values.size(), 0.0, scale);
    }
    return Tensor::from_data(values, {rows, cols});
}

/// A random size in 1..10, as randi(10).
int64_t aux_random_size(Rng &rng) {
    double u;
    rng.uniform(&u, 1, 0.0, 10.0);
    return std::min<int64_t>(10, int64_t(u) + 1);
}

/// The size if the inputs give it: given, else that of the center or the radii.
std::optional<std::array<int64_t, 2>>
aux_given_size(const std::optional<std::array<int64_t, 2>> &dimension,
               const std::optional<Tensor> &center, const std::optional<Tensor> &max_radius) {
    if (dimension) {
        return dimension;
    }
    if (center) {
        return std::array<int64_t, 2>{center->size(-2), center->size(-1)};
    }
    if (max_radius) {
        return std::array<int64_t, 2>{max_radius->size(-2), max_radius->size(-1)};
    }
    return std::nullopt;
}

/// The size: given, else that of the center or the radii, else random.
std::array<int64_t, 2> aux_size(Rng &rng, const std::optional<std::array<int64_t, 2>> &dimension,
                                const std::optional<Tensor> &center,
                                const std::optional<Tensor> &max_radius) {
    const auto n = aux_given_size(dimension, center, max_radius);
    if (n) {
        return *n;
    }
    const int64_t rows = aux_random_size(rng);
    return {rows, aux_random_size(rng)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::generate_random_matrix are wrong.
void aux_check_inputs(const std::optional<std::array<int64_t, 2>> &dimension,
                      const std::optional<Tensor> &center,
                      const std::optional<Tensor> &max_radius) {
    if (!(!dimension || (dimension->at(0) >= 1 && dimension->at(1) >= 1))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random_matrix: the dimension needs rows, columns >= 1"));
    }
    if (!(!max_radius || max_radius->min().item() >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random_matrix: max_radius must be nonnegative"));
    }
    // the given center and radius are matrices of one shape (a single radius is repeated)
    const std::optional<std::array<int64_t, 2>> n = aux_given_size(dimension, center, max_radius);
    if (!n) {
        return;
    }
    const Shape drawn{(*n)[0], (*n)[1]};
    const Shape c_shape = center ? center->shape() : drawn;
    const Shape r_shape = max_radius && max_radius->numel() != 1 ? max_radius->shape() : drawn;
    if (!(c_shape.size() == 2 && c_shape == r_shape)) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "generate_random_matrix: the center and the radius must be matrices of one shape, "
            "got " +
                shape_text(c_shape) + " and " + shape_text(r_shape));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::generate_random_matrix(
    Rng &rng, std::optional<std::array<int64_t, 2>> dimension, const std::optional<Tensor> &center,
    const std::optional<Tensor> &max_radius) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, center, max_radius);
    }

    // 1. the size: given, else that of the center or the radii, else random
    const std::array<int64_t, 2> n = aux_size(rng, dimension, center, max_radius);
    // 2. the center: given or randomly drawn
    const Tensor c = center ? *center : aux_random(rng, n[0], n[1], 10.0, true);
    // 3. the radius: given or randomly drawn
    Tensor r = max_radius ? *max_radius : aux_random(rng, n[0], n[1], 10.0, false);
    // 4. one radius for all
    if (max_radius && r.numel() == 1) {
        r = r.reshape({1, 1}).tile({n[0], n[1]});
    }
    // 5. the matrix
    return from_center_delta(c, r);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
