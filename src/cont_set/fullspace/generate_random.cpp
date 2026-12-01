// generate_random - a random whole space, as CORA's fullspace.generateRandom
//
// Syntax:
//           F = Fullspace::generate_random(rng);   F = Fullspace::generate_random(rng, 3);
//
// Inputs:
//           rng - random numbers (its seed makes the result repeatable)
//           dimension - >= 0 (CORA's 'Dimension'); default: a random integer in 1..10, as randi(10)
//
// Outputs:
//           F - the whole space of n dimensions
//
// See also: EmptySet::generate_random, Interval::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   04-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::generate_random(Rng &rng, std::optional<int64_t> dimension) {
    detail::InputChecks checks; // ---
    CORA_CHECK(!dimension || *dimension >= 0, Error::wrong_value, [&] {
        return "generate_random: the dimension must be nonnegative, got " +
               std::to_string(*dimension);
    });
    // end of input checks ---

    return Fullspace(dimension ? *dimension : priv_random_dimension(rng));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
