// generate_random - a random whole space
//
// The set has no random data but its dimension: the given one, or a random integer in 1..10 drawn
// from rng. Raises Error::wrong_value if the given dimension is negative.
//
// Syntax:
//           F = Fullspace::generate_random(rng);
//           F = Fullspace::generate_random(rng, n);
//
// Inputs:
//           rng - the generator of the random numbers; its seed makes the result repeatable
//           n - the dimension, an integer >= 0; default: a random integer in 1..10
//
// Outputs:
//           F - the whole space of n dimensions
//
// See also: EmptySet::generate_random, Interval::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension) {
    if (!(!dimension || *dimension >= 0)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be nonnegative, got " +
                                          std::to_string(*dimension));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::generate_random(Rng &rng, std::optional<int64_t> dimension) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension);
    }

    // 1. dimension given or drawn
    return Fullspace(dimension ? *dimension : priv_random_dimension(rng));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
