// generate_random - the Taylor models of a random interval
//
// A random interval (Interval::generate_random) as Taylor models, one variable per coordinate.
//
// Syntax:
//           std::vector<Taylm> T = Taylm::generate_random(rng);
//           std::vector<Taylm> T = Taylm::generate_random(rng, n);
//
// Inputs:
//           rng - the random numbers
//           n - the number of models, at least 1; optional, default random
//
// Outputs:
//           T - one model per coordinate
//
// See also: Taylm::from_interval

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::generate_random(Rng &rng, std::optional<int64_t> dimension) {
    // check inputs
    InputChecks checks;

    // 1. Interval::generate_random checks the dimension
    checks.hand_over();
    // 2. the models of a random interval
    return from_interval(Interval::generate_random(rng, dimension));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
