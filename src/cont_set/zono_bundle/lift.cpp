// lift - a zonotope bundle in a space of higher dimension, with its states at given positions
//
// Every member is lifted by Zonotope::lift. CORA's lift_ projects onto dims instead, the inverse
// permutation (docs/cora-differences.md).
//
// Syntax:
//           ZonoBundle zBl = bundle.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space
//           dims - the position (0-based) of each state; N positions, each used once
//
// Outputs:
//           zBl - the bundle whose state dims[i] is state i of bundle
//
// See also: Zonotope::lift

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@zonoBundle/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::lift are wrong.
void aux_check_inputs(const ZonoBundle &self, int64_t N, const std::vector<int64_t> &dims) {
    detail::check_project_high_dim(self.dim(), N, dims, "lift");
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, dims);
    }

    // 1. the lifted members
    std::vector<Zonotope> lifted;
    // 2. room for one result per member
    lifted.reserve(Z_.size());
    // 3. each member lifted
    for (const Zonotope &Z : Z_) {
        lifted.push_back(Z.lift(N, dims));
    }
    // 4. the bundle
    return ZonoBundle(std::move(lifted));
}

Set ZonoBundle::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. the lift by its permutation
    return lift(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
