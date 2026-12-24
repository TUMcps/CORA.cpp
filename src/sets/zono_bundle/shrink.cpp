// shrink - smaller zonotopes for a zonotope bundle
//
// Every member is reduced to order 1: the box of its generators in the basis of its n longest
// generators, of twice the reach of the generators in that basis (the member stays where it has at
// most n generators or the basis has no certified inverse). Each new member i is the parallelotope
// around the intersection of the reduced members in the directions of the i-th of them. CORA's
// function fails for every input (docs/cora-differences.md); this is CORALean's algorithm and its
// order, which bounds the intersection by the members' boxes, not by linear programs. Not a
// batch.
//
// Syntax:
//           result = bundle.shrink();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//
// Outputs:
//           result - a bundle of as many parallelotopes that holds the bundle
//
// Guarantee: outer
//
// Gradients:
//           through the centers and generators; the choice and the inverse of the directions are
//           constants
//
// Failure behavior:
//           a batch raises Error::not_supported
//
// See also: reduce, reduce_combined

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/shrink.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Z reduced to order 1: the box of the generators in the basis of the n longest, of
/// twice their reach; Z where there is nothing to reduce or no certified inverse.
Zonotope aux_box_in_basis(const Zonotope &Z) {
    const Tensor &G = Z.generators();
    if (G.shape()[0] <= Z.dim()) {
        return Z;
    }
    const Tensor rows = priv_longest_rows(G);
    const auto [inverse, certified] = priv_checked_inverse(rows.matrix_transpose(), true);
    if (!certified) {
        return Z;
    }
    // the reach of the generators along every direction, the largest for all of them
    const Tensor reach = inverse.matmul(G.matrix_transpose()).abs_sum().max();
    return Zonotope(Z.center(), rows.multiply(reach + reach));
}


/// Every member reduced to order 1.
std::vector<Zonotope> aux_reduced(const std::vector<Zonotope> &members) {
    std::vector<Zonotope> reduced;
    reduced.reserve(members.size());
    for (const Zonotope &Z : members) {
        reduced.push_back(aux_box_in_basis(Z));
    }
    return reduced;
}

/// For each member the parallelotope around all of them, in the directions of its first n
/// generators (zero rows where it has fewer).
std::vector<Zonotope> aux_parallelotopes(const std::vector<Zonotope> &members, int64_t n) {
    std::vector<Zonotope> result;
    result.reserve(members.size());
    for (const Zonotope &Z : members) {
        const Tensor &G = Z.generators();
        const int64_t k = std::min<int64_t>(G.shape()[0], n);
        const Tensor rows = Tensor::concat({G.slice(-2, 0, k), G.zeros_like({n - k, n})}, 0);
        result.push_back(priv_enclosing_parallelotope(members, rows));
    }
    return result;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::shrink are wrong.
void aux_check_inputs(const ZonoBundle &self) {
    priv_check_batch(self.zonotopes().front().center().expand_dims(-1));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::shrink() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. every member reduced to order 1
    const std::vector<Zonotope> reduced = aux_reduced(Z_);
    // 2. a parallelotope around all of them per member
    return ZonoBundle(aux_parallelotopes(reduced, dim()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
