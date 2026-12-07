// is_full_dim - whether the empty set has a nonempty interior, as CORA's emptySet.isFullDim
//
// Syntax:
//           bool b = E.is_full_dim();
//           bool b = E.is_full_dim(tol);
//
// Inputs:
//           tol - ignored
//
// Outputs:
//           b - false
//
// See also: is_bounded, Interval::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// The generic entry has checked tol; the answer does not depend on it.
bool EmptySet::is_full_dim_impl(Tol) const { return false; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
