// generate_random - a random capsule
//
// The center is 5 N(0, 1)^n, the radius uniform in [0, 5], the generator uniform in [0, 1]^n, drawn
// in this order. The dimension is the given one, else the length of the center, else uniform in
// 1..10.
//
// Syntax:
//           C = Capsule::generate_random(rng);
//           C = Capsule::generate_random(rng, n);
//           C = Capsule::generate_random(rng, n, center);
//           C = Capsule::generate_random(rng, n, center, radius);
//
// Inputs:
//           rng - the generator of the random numbers
//           n - the dimension, optional
//           center - the center, optional (n)
//           radius - the radius, optional, nonnegative
//
// Outputs:
//           C - a capsule of dimension n
//
// See also: Zonotope::generate_random

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension, const std::optional<Tensor> &center,
                      const std::optional<double> &radius) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!center || center->ndim() >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: the center must be a vector (..., n)"));
    }
    if (!(!(dimension && center) || center->size(-1) == *dimension)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("generate_random: the center and the dimension differ"));
    }
    if (!(!radius || *radius >= 0.0)) {
        CORA_FAIL(Error::wrong_value,
                  "generate_random: the radius must be nonnegative, got " + format_number(*radius));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Capsule Capsule::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                   const std::optional<Tensor> &center,
                                                   std::optional<double> radius) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, center, radius);
    }

    // 1. dimension: given, of the center, or randomly drawn
    const int64_t n = dimension ? *dimension
                      : center  ? center->size(-1)
                                : priv_random_dimension(rng);
    // 2. center: given or randomly drawn
    const Tensor c = center ? *center : Tensor::from_data(rng.normal(std::size_t(n), 5.0), {n});
    // 3. radius: given or randomly drawn
    const double r = radius ? *radius : rng.uniform(0.0, 5.0);
    // 4. generator: randomly drawn
    const Tensor g = Tensor::from_data(rng.uniform(std::size_t(n), 0.0, 1.0), {n});
    // 5. capsule
    return {c, g, r};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
