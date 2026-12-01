// factor_polytope_of - the factor_polytope_of of ConZonotope
//
// Syntax:
//           res = ConZonotope::factor_polytope_of(c, G, A, b);
//
// Inputs:
//           c - a Tensor
//           G - a Tensor
//           A - a Tensor
//           b - a Tensor
//
// Outputs:
//           res - a Polytope
//
// See also: con_zonotope

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConZonotope, split from con_zonotope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cont_set/con_zonotope/private/priv_refusal.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// the factor polytope {x | A x = b} of checked data: the equalities, no inequality rows
Polytope ConZonotope::factor_polytope_of(const Tensor &c, const Tensor &G, Tensor A, Tensor b) {
    detail::Entry entry;
    // the checks of the data, which an operation's own sets skip
    const detail::Refusal refusal = entry.check() ? priv_refusal(c, G, A, b) : std::nullopt;
    CORA_CHECK(!refusal, refusal->first, [&] { return refusal->second; });
    return Polytope::equalities(std::move(A), std::move(b));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
