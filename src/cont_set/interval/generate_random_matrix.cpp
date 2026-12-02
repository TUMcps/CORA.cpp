// generate_random_matrix - a random interval matrix, as CORA's intervalMatrix.generateRandom
//
// Syntax:
//           Interval A = Interval::generate_random_matrix(rng);
//           Interval A = Interval::generate_random_matrix(rng, dimension);
//           Interval A = Interval::generate_random_matrix(rng, dimension, center);
//           A = Interval::generate_random_matrix(rng, dimension, center, max_radius);
//
// Inputs:
//           rng - random numbers (its seed makes the result repeatable)
//           dimension - {rows, cols}, default the shape of center or max_radius, else 1..10
//           center - matrix, default 10 N(0, 1) per entry
//           max_radius - radii >= 0, or one number for all entries, default 10 U[0, 1] per entry
//
// Outputs:
//           A - the interval matrix of the center and the radii: center +- radius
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
#include "cora/global/rng.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random rows x cols matrix: scale * N(0, 1), or scale * U[0, 1].
CORA_FROM_NUMBERS Tensor aux_random(Rng &rng, int64_t rows, int64_t cols, double scale,
                                    bool normal) {
    std::vector<double> values(rows * cols);
    if (normal)
        rng.normal(values.data(), values.size(), scale);
    else
        rng.uniform(values.data(), values.size(), 0.0, scale);
    return Tensor::from_data(values, {rows, cols});
}

/// A random size in 1..10, as randi(10).
int64_t aux_random_size(Rng &rng) {
    double u;
    rng.uniform(&u, 1, 0.0, 10.0);
    return std::min<int64_t>(10, int64_t(u) + 1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::generate_random_matrix are wrong.
void aux_check_inputs(const std::optional<std::array<int64_t, 2>> &dimension,
                      const std::optional<Tensor> &max_radius) {
    if (!(!dimension || (dimension->at(0) >= 1 && dimension->at(1) >= 1)))
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random_matrix: the dimension needs rows, columns >= 1"));
    if (!(!max_radius || max_radius->min().item() >= 0))
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random_matrix: max_radius must be nonnegative"));
}

/// Raises if the inputs of Interval::generate_random_matrix are wrong.
void aux_check_late(const Tensor &c, const Tensor &r) {
    if (!(c.ndim() == 2 && c.shape() == r.shape()))
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "generate_random_matrix: the center and the radius must be matrices of one shape, "
            "got " +
                shape_text(c.shape()) + " and " + shape_text(r.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::generate_random_matrix(
    Rng &rng, std::optional<std::array<int64_t, 2>> dimension, const std::optional<Tensor> &center,
    const std::optional<Tensor> &max_radius) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(dimension, max_radius);

    // 1. the size: given, else that of the center or the radii, else random
    std::array<int64_t, 2> n{0, 0};
    // 2. given or from the parts
    if (dimension)
        n = *dimension;
    else if (center)
        n = {center->size(-2), center->size(-1)};
    else if (max_radius)
        n = {max_radius->size(-2), max_radius->size(-1)};
    else
        n = {aux_random_size(rng), aux_random_size(rng)};
    // 3. the center
    const Tensor c = center ? *center : aux_random(rng, n[0], n[1], 10.0, true);
    // 4. the radius
    Tensor r = max_radius ? *max_radius : aux_random(rng, n[0], n[1], 10.0, false);
    // 5. one radius for all
    if (max_radius && r.numel() == 1) r = r.reshape({1, 1}).tile({n[0], n[1]});

    if (checks.on()) aux_check_late(c, r);

    // 6. the matrix
    return from_center_delta(c, r);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
