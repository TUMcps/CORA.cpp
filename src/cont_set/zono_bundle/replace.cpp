// replace - a zonotope bundle with one member replaced
//
// Syntax:
//           R = bundle.replace(index, Z);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           index - the member to replace, 0-based, in 0..k-1 (Error::wrong_value otherwise)
//           Z - the new member, of dimension n and the batch shape of the bundle
//
// Outputs:
//           R - the bundle with the member index replaced by Z
//
// See also: ZonoBundle::ZonoBundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/replace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::replace are wrong.
void aux_check_inputs(const ZonoBundle &self, int64_t index, const Zonotope &Z) {
    if (!(index >= 0 && index < self.parallel_sets())) {
        CORA_FAIL(Error::wrong_value, "replace: the index " + std::to_string(index) +
                                          " is not in [0, " + std::to_string(self.parallel_sets()) +
                                          ")");
    }
    priv_check_operand(self, Z.dim(), Z.center().expand_dims(-1), "replace");
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::replace(int64_t index, const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, index, Z);
    }

    // 1. the members
    std::vector<Zonotope> members = Z_;
    // 2. the member at the index is replaced
    members[std::size_t(index)] = Z;
    // 3. the bundle
    return ZonoBundle(std::move(members));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
