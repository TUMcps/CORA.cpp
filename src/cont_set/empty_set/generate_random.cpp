// generate_random - a random empty set, as CORA's emptySet.generateRandom
//
// Syntax:
//           E = EmptySet::generate_random(rng);
//           E = EmptySet::generate_random(rng, 3);
//
// Inputs:
//           rng - random numbers (its seed makes the result repeatable)
//           dimension - >= 0 (CORA's 'Dimension'); default: a random integer in 1..10, as randi(10)
//
// Outputs:
//           E - the empty set of n dimensions
//
// See also: Fullspace::generate_random, Interval::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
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

/// Raises if the inputs of EmptySet::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension) {
    if (!(!dimension || *dimension >= 0)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be nonnegative, got " +
                                          std::to_string(*dimension));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::generate_random(Rng &rng, std::optional<int64_t> dimension) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension);
    }

    // 1. dimension given or drawn
    return EmptySet(dimension ? *dimension : priv_random_dimension(rng));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
