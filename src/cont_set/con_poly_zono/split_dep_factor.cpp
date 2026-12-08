// split_dep_factor - the halves of the set along a factor, as CORA's splitDepFactor
//
// The factor id restricted to [-1, 0] and to [0, 1] (get_subset at the centers -1/2 and 1/2 of
// radius 1/2, CORALean's splitDepFactor): the halves cover the set.
//
// Syntax:
//           [S1, S2] = cPZ.split_dep_factor(id);
//
// Inputs:
//           id - an identifier of the set
//
// Outputs:
//           S1, S2 - the halves
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/splitDepFactor.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::split_dep_factor are wrong.
void aux_check_inputs(const ConPolyZono &self, int64_t id) {
    if (!(priv_find_id(self.ids(), id) >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "split_dep_factor: " + std::to_string(id) + " is not an identifier of the set");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<ConPolyZono, ConPolyZono> ConPolyZono::split_dep_factor(int64_t id) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, id);
    }

    // 1. the range of the factor and its middle
    const Tensor lo = c().full_like({1}, -1.0), mid = c().zeros_like({1}), hi = c().ones_like({1});
    // 2. the subsets of both halves
    return {get_subset(id, Interval(lo, mid)), get_subset(id, Interval(mid, hi))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
