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

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `count` numbers uniform in [low, high].
std::vector<double> aux_uniform(Rng &rng, int64_t count, double low, double high) {
    std::vector<double> values(count);
    rng.uniform(values.data(), values.size(), low, high);
    return values;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<Tensor> &max_radius) {
    if (!(!dimension || *dimension >= 1))
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    if (!(!max_radius || max_radius->min().item() >= 0))
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: max_radius must be nonnegative"));
}

/// Raises if the inputs of Interval::generate_random are wrong.
void aux_check_late(int64_t n, const Tensor &c, const Tensor &r) {
    const Shape vector{n};
    if (!(c.shape() == vector && r.shape() == vector))
        CORA_FAIL(Error::wrong_value,
                  "generate_random: the center and max_radius must be vectors of the "
                  "dimension " +
                      std::to_string(n));
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                     const std::optional<Tensor> &center,
                                                     const std::optional<Tensor> &max_radius) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(dimension, max_radius);

    // 1. the dimension: given, else that of the center or the radii, else random
    int64_t n = 0;
    // 2. given or from the parts
    if (dimension)
        n = *dimension;
    else if (center)
        n = center->size(-1);
    else if (max_radius && max_radius->numel() > 1)
        n = max_radius->size(-1);
    else
        n = priv_random_dimension(rng);
    // 3. what is drawn lives where the given center or radii do, else on the current backend
    const Tensor *given = center ? &*center : max_radius ? &*max_radius : nullptr;
    // 4. the draw
    const auto draw = [&](double low, double high) {
        const std::vector<double> values = aux_uniform(rng, n, low, high);
        return given ? Tensor::like(*given, values, {n}) : Tensor::from_data(values, {n});
    };
    // 5. the center
    const Tensor c = center ? *center : draw(-2.0, 2.0);
    // 6. the radius
    Tensor r = max_radius ? *max_radius : draw(0.0, 10.0);
    // 7. one radius for all
    if (r.numel() == 1) r = r.reshape({1}).tile({n});

    if (checks.on()) aux_check_late(n, c, r);

    // 8. the radius, symmetric to keep the center
    const Tensor radius = (r * 0.5).multiply(draw(0.0, 1.0));
    // 9. the box
    return {c - radius, c + radius};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
