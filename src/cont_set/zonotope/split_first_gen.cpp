// split_first_gen - the two halves along the generator that is least orthogonal to the others
//
// The score is sum_k |g_j' g_k| (the first of equal ones); the centers are c - g_j/2 and c +
// g_j/2. CORA passes j to a split by coordinate of the box around Z, so its halves belong to
// another coordinate; CORA.cpp splits generator j. Without generators both are Z. CORA's cell
// array of zonotopes is a loop over this. Not a batch.
//
// Syntax:
//           [Z1, Z2] = Z.split_first_gen();
//
// Inputs:
//           -
//
// Outputs:
//           Z1, Z2 - the halves along the generator j of the largest score; they cover Z
//
// See also: split, split_longest_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/splitFirstGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::split_first_gen are wrong.
void aux_check_inputs(const Tensor &G) {
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("split_first_gen: a generator per zonotope: it supports a single "
                              "zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Zonotope> Zonotope::split_first_gen() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_);
    }

    // 1. no generators: nothing to split
    if (nr_generators() == 0) {
        return {*this, *this};
    }
    // 2. the choice is made on detached values and carries no gradient
    const Tensor values = G_.detach();
    // 3. score of each generator: its alignment with the others
    const Tensor score = values.matmul(values.matrix_transpose()).abs().sum(-1);
    // 4. halves: split along the best generator
    return priv_split_generator(*this, int64_t(score.argmax(0).item()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
