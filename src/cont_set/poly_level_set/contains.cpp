// contains - the contains of PolyLevelSet
//
// Syntax:
//           res = P.contains(x);
//           res = P.contains(x, tol);
//
// Inputs:
//           x - a Tensor
//           tol - a Tol
//
// Outputs:
//           res - a bool
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

bool PolyLevelSet::contains(const Tensor &x, Tol tol) const {
    detail::Entry entry;
    CORA_CHECK(is_vector(x, p_), Error::dimension_mismatch, [&] {
        return "contains: the points must be (..., " + std::to_string(p_) + "), got the shape " +
               shape_text(x.shape());
    });
    // the box [-1, 1]^p, then the rows
    const double t = resolve_tol(entry, tol, x.dtype(), "contains");
    if (x.numel() > 0 && x.abs().max().item() > 1.0 + t) return false;
    return num_rows() == 0 || level_set().contains(x, tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
