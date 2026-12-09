// interval - the interval hull of the empty set
//
// Syntax:
//           I = E.interval();
//
// Inputs:
//           E - the empty set of dimension n
//
// Outputs:
//           I - the empty interval of dimension n
//
// See also: Interval::empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/empty_set/empty_set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval EmptySet::interval_impl() const { return Interval::empty(n_); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
