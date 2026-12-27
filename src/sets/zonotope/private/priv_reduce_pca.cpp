// priv_reduce_pca - the reduction of a zonotope by the principal axes, to an order
//
// The n (order - 1) generators that cost the most to box stay, the others become the box in their
// principal axes (Zonotope::reduce_pca). With at most n * order generators the zonotope stays.
//
// Syntax:
//           Zred = priv_reduce_pca(Z, order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           order - the order, at least 1
//
// Outputs:
//           Zred - a zonotope of at most n * order generators that contains Z
//
// Guarantee: outer
//
// See also: Zonotope::reduce_pca, Zonotope::volume, Zonotope::unite

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reducePCA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope priv_reduce_pca(const Zonotope &Z, int order) {
    // 1. the generators that stay and those that are reduced
    const auto [kept, picked] = priv_picked_generators(Z.generators(), order);
    // 2. few enough: nothing to reduce
    if (picked.size(0) == 0) {
        return Z;
    }
    // 3. the reduced ones as the box in their principal axes
    const Tensor box = Zonotope(Z.center(), picked).reduce_pca().generators();
    // 4. the zonotope of both
    return {Z.center(), Tensor::concat({kept, box}, -2)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
