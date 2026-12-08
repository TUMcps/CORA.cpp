// is_full_dim - whether the whole space has a nonempty interior
//
// It has, for every tolerance.
//
// Syntax:
//           b = F.is_full_dim();
//           b = F.is_full_dim(tol);
//
// Inputs:
//           F - the whole space
//           tol - nonnegative; checked, changes nothing; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           b - true
//
// See also: Interval::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// The generic entry has checked tol; the answer does not depend on it.
bool Fullspace::is_full_dim_impl(Tol) const { return true; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
