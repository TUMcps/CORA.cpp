// compact - the compact form of an interval, which is the interval itself
//
// An interval has no redundant representation, so the method and the tolerance are not read.
//
// Syntax:
//           R = S.compact();
//           R = S.compact(method);
//           R = S.compact(method, tol);
//
// Inputs:
//           S - an interval
//           method - ignored (any string); optional
//           tol - ignored; optional
//
// Outputs:
//           R - the interval itself
//
// See also: ContSet::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Interval::compact_impl(const std::optional<std::string> &, Tol) const { return *this; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
