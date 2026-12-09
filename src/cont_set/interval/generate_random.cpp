// generate_random - a random interval
//
// The center c and the radii r are given or drawn; the interval is [c - u r / 2, c + u r / 2],
// where u is uniform in [0, 1] per entry. The dimension is the given one, else that of the center
// or of the radii, else random in 1..10.
//
// Syntax:
//           I = Interval::generate_random(rng);
//           I = Interval::generate_random(rng, dimension);
//           I = Interval::generate_random(rng, dimension, center);
//           I = Interval::generate_random(rng, dimension, center, max_radius);
//
// Inputs:
//           rng - the random number generator; its seed makes the result repeatable
//           dimension - the dimension n, at least 1 (Error::wrong_value); optional, default: that
//             of center or max_radius, else random in 1..10
//           center - the center c (n); optional, default: uniform in [-2, 2] per entry
//           max_radius - the largest radius r (n), or one number for all entries, nonnegative
//             (Error::wrong_value); optional, default: uniform in [0, 10] per entry
//
// Outputs:
//           I - the interval with bounds (n); of the backend of center or max_radius, if given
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
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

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
    // 7. the interval
    return {c - radius, c + radius};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
