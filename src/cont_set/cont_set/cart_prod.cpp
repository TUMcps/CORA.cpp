// cart_prod - the Cartesian product of two sets, as CORA's contSet.cartProd
//
// Syntax:
//           S = cart_prod(S1, S2);
//
// Inputs:
//           S1, S2 - sets of any dimensions
//
// Outputs:
//           S - {(x, y) | x in S1, y in S2}, of dimension dim(S1) + dim(S2)
//
// See also: registry, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/cartProd.m
// CORA: contSet/@contSet/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set cart_prod(const ContSet &S1, const ContSet &S2) {
    // 1. dispatch to the classes of the sets
    return detail::dispatch(BinaryOp::cart_prod, S1, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
