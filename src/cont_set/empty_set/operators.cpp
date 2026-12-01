// operators - the operators of EmptySet
//
// See also: empty_set

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// Operators, as CORA writes them: a matrix or a number times the empty set.
EmptySet operator*(const Tensor &M, const EmptySet &E) { return E.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

EmptySet operator*(const Interval &M, const EmptySet &E) { return E.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

EmptySet operator*(double s, const EmptySet &E) { return E.linear_map(s); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
