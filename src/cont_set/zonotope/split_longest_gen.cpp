// split_longest_gen - the two halves along the longest generator
//
// The first of equal generators g_j; the centers are c + g_j/2 and c - g_j/2 in CORA's order, g_j
// halved in both. Without generators both are Z. Not a batch.
//
// Syntax:
//           [Z1, Z2] = Z.split_longest_gen();
//
// Inputs:
//           -
//
// Outputs:
//           Z1, Z2 - the halves along the generator of largest squared length; they cover Z
//
// See also: split, split_first_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/splitLongestGen.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::split_longest_gen are wrong.
void aux_check_inputs(const Tensor &G) {
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("split_longest_gen: a generator per zonotope: it supports a single "
                              "zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Zonotope> Zonotope::split_longest_gen() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_);
    }

    // 1. no generators: nothing to split
    if (nr_generators() == 0) {
        return {*this, *this};
    }
    // 2. squared length of each generator: the choice carries no gradient
    const Tensor length = G_.detach().square().sum(-1);
    // 3. split along the longest generator
    const auto [lower, upper] = priv_split_generator(*this, int64_t(length.argmax(0).item()));
    // 4. halves, the upper first
    return {upper, lower};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
