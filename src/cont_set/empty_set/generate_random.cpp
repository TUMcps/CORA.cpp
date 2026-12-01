// generate_random - a random empty set, as CORA's emptySet.generateRandom
//
// Syntax:
//           E = EmptySet::generate_random(rng);   E = EmptySet::generate_random(rng, 3);
//
// Inputs:
//           rng - random numbers (its seed makes the result repeatable)
//           dimension - >= 0 (CORA's 'Dimension'); default: a random integer in 1..10, as randi(10)
//
// Outputs:
//           E - the empty set of n dimensions
//
// See also: Fullspace::generate_random, Interval::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   04-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::generate_random(Rng &rng, std::optional<int64_t> dimension) {
    detail::InputChecks checks; // ---
    CORA_CHECK(!dimension || *dimension >= 0, Error::wrong_value, [&] {
        return "generate_random: the dimension must be nonnegative, got " +
               std::to_string(*dimension);
    });
    // end of input checks ---

    return EmptySet(dimension ? *dimension : priv_random_dimension(rng));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
