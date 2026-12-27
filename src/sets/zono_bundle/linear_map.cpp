// linear_map - the image of a zonotope bundle under a matrix
//
// Every member is mapped on its own: an enclosure of the image of the intersection, exact when the
// matrix is injective. An interval matrix maps every member by Zonotope::linear_map.
//
// Syntax:
//           R = bundle.linear_map(M);
//           R = bundle.linear_map(I);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           M - a matrix (..., k, n); Error::dimension_mismatch if it has not n columns
//           I - an interval matrix: an Interval with bounds (k, n)
//
// Outputs:
//           R - the bundle of the images of the members, of dimension k
//
// See also: Zonotope::linear_map, plus
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@zonoBundle/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every member mapped by the matrix or the interval matrix M.
template <class Matrix>
ZonoBundle aux_mapped(const std::vector<Zonotope> &members, const Matrix &M) {
    std::vector<Zonotope> mapped;
    mapped.reserve(members.size());
    for (const Zonotope &Z : members) {
        mapped.push_back(Z.linear_map(M));
    }
    return ZonoBundle(std::move(mapped));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::linear_map are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tensor &M) {
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. the map applies to every member
    return aux_mapped(Z_, M);
}

ZonoBundle ZonoBundle::linear_map(const Interval &M) const {
    // 1. the map applies to every member, which checks the matrix
    return aux_mapped(Z_, M);
}

Set ZonoBundle::linear_map_impl(const Tensor &M) const { return aux_mapped(Z_, M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
