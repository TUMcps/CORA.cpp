// generate_random - a random interval, as CORA's interval.generateRandom
//
// Syntax:
//           Interval I = Interval::generate_random(rng);
//           Interval I = Interval::generate_random(rng, dimension);
//           Interval I = Interval::generate_random(rng, dimension, center);
//           I = Interval::generate_random(rng, dimension, center, max_radius);
//
// Inputs:
//           rng - random numbers (its seed makes the result repeatable)
//           dimension - default the dimension of center or max_radius, else random in 1..10
//           center - a vector, default U[-2, 2] per entry
//           max_radius - radii >= 0, or one number for all entries, default U[0, 10] per entry
//
// Outputs:
//           I - box with the center and radius max_radius/2*u, u ~ U[0, 1] per entry
//
// See also: Zonotope::generate_random

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@interval/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `count` numbers uniform in [low, high].
std::vector<double> aux_uniform(Rng &rng, int64_t count, double low, double high) {
    std::vector<double> values(count);
    rng.uniform(values.data(), values.size(), low, high);
    return values;
}

/// The dimension if the inputs give it: given, else that of the center or the radii.
std::optional<int64_t> aux_given_dimension(const std::optional<int64_t> &dimension,
                                           const std::optional<Tensor> &center,
                                           const std::optional<Tensor> &max_radius) {
    if (dimension) {
        return dimension;
    }
    if (center) {
        return center->size(-1);
    }
    if (max_radius && max_radius->numel() > 1) {
        return max_radius->size(-1);
    }
    return std::nullopt;
}

/// The dimension: given, else that of the center or the radii, else random.
int64_t aux_dimension(Rng &rng, const std::optional<int64_t> &dimension,
                      const std::optional<Tensor> &center,
                      const std::optional<Tensor> &max_radius) {
    const std::optional<int64_t> n = aux_given_dimension(dimension, center, max_radius);
    return n ? *n : priv_random_dimension(rng);
}

/// A vector of n numbers uniform in [low, high]; it lives where the given center or radii do, else
/// on the current backend.
CORA_FROM_NUMBERS Tensor aux_draw(Rng &rng, int64_t n, const Tensor *given, double low,
                                  double high) {
    const std::vector<double> values = aux_uniform(rng, n, low, high);
    return given ? Tensor::like(*given, values, {n}) : Tensor::from_data(values, {n});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension, const std::optional<Tensor> &center,
                      const std::optional<Tensor> &max_radius) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!max_radius || max_radius->min().item() >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: max_radius must be nonnegative"));
    }
    // the given center and radii are vectors of the dimension (a single radius is repeated)
    const std::optional<int64_t> n = aux_given_dimension(dimension, center, max_radius);
    if (!n) {
        return;
    }
    const Shape vector{*n};
    if (!((!center || center->shape() == vector) &&
          (!max_radius || max_radius->numel() == 1 || max_radius->shape() == vector))) {
        CORA_FAIL(Error::wrong_value,
                  "generate_random: the center and max_radius must be vectors of the "
                  "dimension " +
                      std::to_string(*n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                     const std::optional<Tensor> &center,
                                                     const std::optional<Tensor> &max_radius) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, center, max_radius);
    }

    // 1. the dimension: given, else that of the center or the radii, else random
    const int64_t n = aux_dimension(rng, dimension, center, max_radius);
    // 2. what is drawn lives where the given center or radii do
    const Tensor *given = center ? &*center : max_radius ? &*max_radius : nullptr;
    // 3. the center: given or randomly drawn
    const Tensor c = center ? *center : aux_draw(rng, n, given, -2.0, 2.0);
    // 4. the radius: given or randomly drawn
    Tensor r = max_radius ? *max_radius : aux_draw(rng, n, given, 0.0, 10.0);
    // 5. one radius for all
    if (r.numel() == 1) {
        r = r.reshape({1}).tile({n});
    }
    // 6. the radius, symmetric to keep the center
    const Tensor radius = (r * 0.5).multiply(aux_draw(rng, n, given, 0.0, 1.0));
    // 7. the box
    return {c - radius, c + radius};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
