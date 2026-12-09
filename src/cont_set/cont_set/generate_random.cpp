// generate_random - a random set of one of the admissible classes
//
// One of the admissible classes is drawn uniformly, then a random set of it of the given dimension.
// Only "interval" and "zonotope" are implemented (another name is Error::not_supported).
// Error::wrong_value for no class or a dimension below 1.
//
// Syntax:
//           Set S = ContSet::generate_random(rng);
//           Set S = ContSet::generate_random(rng, n);
//           Set S = ContSet::generate_random(rng, n, admissible);
//
// Inputs:
//           rng - the random number generator; its seed makes the set repeatable
//           n - the dimension of the set (default: uniform in 1..10)
//           admissible - the classes to draw from (optional):
//             "interval"   an interval, Interval::generate_random
//             "zonotope"   Zonotope::generate_random
//
// Outputs:
//           S - the random set
//
// See also: Interval::generate_random, Zonotope::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A uniform integer in 0..count-1.
int64_t aux_uniform_index(Rng &rng, int64_t count) {
    double u = 0.0;
    rng.uniform(&u, 1, 0.0, 1.0);
    return std::min<int64_t>(count - 1, static_cast<int64_t>(u * static_cast<double>(count)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::generate_random are wrong.
void aux_check_inputs(const std::vector<std::string> &admissible,
                      const std::optional<int64_t> &dimension) {
    if (!(!admissible.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: name at least one admissible class"));
    }
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    for (const std::string &name : admissible) {
        if (!(name == "interval" || name == "zonotope")) {
            CORA_FAIL(Error::not_supported,
                      "generate_random: the class '" + name +
                          "' is not implemented; admissible are 'interval' and 'zonotope'");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Set ContSet::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                               const std::vector<std::string> &admissible) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(admissible, dimension);
    }

    // 1. a class of the admissible ones
    const std::string &name = admissible[static_cast<std::size_t>(
        aux_uniform_index(rng, static_cast<int64_t>(admissible.size())))];
    // 2. the dimension
    const int64_t dim = dimension ? *dimension : priv_random_dimension(rng);
    // 3. an interval
    if (name == "interval") {
        return Interval::generate_random(rng, dim);
    }
    // 4. else a zonotope
    return Zonotope::generate_random(rng, dim);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
