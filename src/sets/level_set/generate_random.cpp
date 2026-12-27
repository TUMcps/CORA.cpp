// generate_random - a random level set
//
// Every constraint is f(x) = sum_i a_i x_i^e_i + b op 0 with a_i uniform in [0, 1], e_i a random
// integer in 1..max_exponent, b standard normal and op drawn from ops.
//
// Syntax:
//           LevelSet ls = LevelSet::generate_random(rng);
//           LevelSet ls = LevelSet::generate_random(rng, n);
//           LevelSet ls = LevelSet::generate_random(rng, n, nr_equations);
//           LevelSet ls = LevelSet::generate_random(rng, n, nr_equations, ops);
//           LevelSet ls = LevelSet::generate_random(rng, n, nr_equations, ops, max_exponent);
//
// Inputs:
//           rng - the random numbers
//           n - the dimension, at least 1; optional, default random in 2..10
//           nr_equations - the number of constraints, at least 1; optional, default random in 2..5
//           ops - the comparisons to draw from, optional, default {le, lt}; eq for one constraint
//           max_exponent - the largest exponent, at least 1; optional, default 3
//
// Outputs:
//           ls - the level set
//
// See also: Interval::generate_random

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random integer in 0, ..., count - 1.
int aux_draw(Rng &rng, int count) {
    return std::min(count - 1, int(rng.uniform(0.0, double(count))));
}

/// One random function of n variables.
tensor::Expr aux_function(Rng &rng, int n, int max_exponent) {
    tensor::Expr f = rng.normal(1, 1.0)[0];
    for (int i = 0; i < n; ++i) {
        const double a = rng.uniform(0.0, 1.0);
        f = f + a * tensor::pow(tensor::Expr::var(i), 1 + aux_draw(rng, max_exponent));
    }
    return f;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::generate_random are wrong.
void aux_check_inputs(std::optional<int64_t> n, std::optional<int64_t> nr,
                      const std::vector<CompOp> &ops, int max_exponent) {
    if ((n && *n < 1) || (nr && *nr < 1) || max_exponent < 1 || ops.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("the dimension, the number of constraints and "
                                                  "max_exponent are at least 1, ops not empty"));
    }
    const bool equality = std::find(ops.begin(), ops.end(), CompOp::eq) != ops.end();
    if (equality && nr.value_or(2) > 1) {
        CORA_FAIL(Error::wrong_value, std::string("an equality only for one constraint"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet LevelSet::generate_random(Rng &rng, std::optional<int64_t> n,
                                   std::optional<int64_t> nr_equations,
                                   const std::vector<CompOp> &ops, int max_exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, nr_equations, ops, max_exponent);
    }

    // 1. the dimension and the number of constraints
    const int dim = n ? int(*n) : 2 + aux_draw(rng, 9);
    const int count = nr_equations ? int(*nr_equations) : 2 + aux_draw(rng, 4);
    // 2. one function and comparison each
    std::vector<tensor::Expr> eq;
    std::vector<CompOp> chosen;
    // 3. drawn in turn
    for (int i = 0; i < count; ++i) {
        eq.push_back(aux_function(rng, dim, max_exponent));
        chosen.push_back(ops[std::size_t(aux_draw(rng, int(ops.size())))]);
    }
    // 4. the level set
    return {eq, dim, chosen};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
