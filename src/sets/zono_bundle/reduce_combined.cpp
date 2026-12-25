// reduce_combined - one zonotope around a zonotope bundle
//
// The directions of the parallelotope are the n longest generators of all members; the result
// is the parallelotope in these directions around the intersection of the members, bounded by their
// boxes (no linear program). CORA's function fails for every input (docs/cora-differences.md); this
// is CORALean's algorithm and its order. Not a batch.
//
// Syntax:
//           Z = bundle.reduce_combined();
//           Z = bundle.reduce_combined(method);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           method - the method (optional):
//             "methC" (default)   the longest generators as directions
//
// Outputs:
//           Z - a zonotope of dimension n with n generators that holds the bundle
//
// Guarantee: outer
//
// Gradients:
//           through the centers and generators; the choice and the inverse of the directions are
//           constants
//
// Failure behavior:
//           another method raises Error::wrong_value, a batch Error::not_supported
//
// See also: reduce, shrink, zonotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/reduceCombined.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of all members (h, n).
Tensor aux_all_generators(const std::vector<Zonotope> &members) {
    std::vector<Tensor> generators;
    generators.reserve(members.size());
    for (const Zonotope &Z : members) {
        generators.push_back(Z.generators());
    }
    return Tensor::concat(generators, 0);
}

/// Raises if the inputs of ZonoBundle::reduce_combined are wrong.
void aux_check_inputs(const ZonoBundle &self, const std::string &method) {
    if (!(method == "methC")) {
        CORA_FAIL(Error::wrong_value, "the method must be 'methC', got '" + method + "'");
    }
    priv_check_batch(self.zonotopes().front().center().expand_dims(-1));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope ZonoBundle::reduce_combined(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method);
    }

    // 1. the parallelotope in the directions of the longest generators of all members
    return priv_enclosing_parallelotope(Z_, priv_longest_rows(aux_all_generators(Z_)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
