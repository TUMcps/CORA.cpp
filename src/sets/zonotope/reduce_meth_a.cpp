// reduce_meth_a - fewer generators for a zonotope, by Method A of Kopetzki et al.
//
// The generators of smallest Girard metric ||g||_1 - ||g||_inf are replaced by the box of a
// parallelotope: of all n-subsets of them the one whose generators P give the parallelotope
// P box(P^-1 Z) of least volume is chosen, and the picked generators are enclosed by the box in
// the directions P (sum of |P^+ g| per direction). The other generators stay. With at most n *
// order nonzero generators the zonotope is returned as it is. The result contains the zonotope.
// All C(r, n) subsets of the r picked generators are examined. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_meth_a();
//           Zred = Z.reduce_meth_a(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_meth_b, reduce_meth_c
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethA.m
// CORA: contSet/@zonotope/private/priv_reorderingFilter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_meth_a are wrong.
void aux_check_inputs(const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_meth_a(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
    }

    // 1. the generators that stay and those that are reduced, for products that exist
    priv_check_products(G_);
    const auto [unreduced, picked] = priv_picked_generators(G_, order);
    // 2. nothing to reduce
    if (picked.shape()[0] == 0) {
        return *this;
    }
    // 3. the choice of the directions is made on detached values, generators as columns
    const Tensor Gr = picked.detach().matrix_transpose(), Gz = G_.detach().matrix_transpose();
    // 4. all n-subsets of the picked generators, their matrices
    const Tensor members = priv_subsets(Gr.arange_like(Gr.shape()[1]), dim());
    const Tensor candidates = priv_column_subsets(Gr, members);
    // 5. the subset whose parallelotope has the least volume
    const Tensor chosen =
        priv_least_volume(members, candidates, members.arange_like(members.shape()[0]), Gz, 1);
    // 6. the directions, one per row
    const Tensor P = picked.take(chosen.reshape({dim()}), -2);
    // 7. the picked generators in a box of those directions, after the ones that stay
    return priv_kept_and_box(*this, unreduced, priv_box_in_directions(P, picked));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
