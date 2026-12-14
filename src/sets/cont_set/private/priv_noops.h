// priv_noops - the failure of an operation that a set class does not implement
//
// It raises Error::noops naming the operation and the class(es).
//
// Syntax:
//           priv_noops("reduce", S);
//           priv_noops("enclose", S1, &S2);
//
// Inputs:
//           operation - the name of the operation
//           S - the set of the class without the operation
//           other - the second operand of an operation on a pair of sets; optional, default:
//             none
//
// Outputs:
//           -
//
// See also: cora/sets/cont_set/cont_set.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/cont_set/cont_set.h"

namespace cora::sets {

[[noreturn]] void priv_noops(const char *operation, const ContSet &S,
                             const ContSet *other = nullptr);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
