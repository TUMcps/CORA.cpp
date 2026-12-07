// priv_finite - a helper of the functions of ConZonotope that several files share
//
// See also: priv_finite.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv_finite.h"

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// Whether every entry of t is finite.
bool priv_finite(const Tensor &t) {
    if (t.numel() == 0) {
        return true;
    }
    return t.detach().isfinite().sum().item() == double(t.numel());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
