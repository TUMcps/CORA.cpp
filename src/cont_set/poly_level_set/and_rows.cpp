// and_rows - the and_rows of PolyLevelSet
//
// Syntax:
//           res = P.and_rows(P);
//
// Inputs:
//           P - a PolyLevelSet
//
// Outputs:
//           res - a PolyLevelSet
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_level_set/private/priv_diag.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::and_rows(const PolyLevelSet &P) const {
    // the monomials of both, the rows of P below
    Exponents R = R_;
    R.insert(R.end(), P.R_.begin(), P.R_.end());
    return {priv_diag(A_, P.A_), Tensor::concat({b_, P.b_}, 0), std::move(R), p_};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
