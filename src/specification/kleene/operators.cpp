// operators - the operators of the Kleene values
//
// &, | and ~ call and_, or_ and not_.
//
// Syntax:
//           Kleene c = a & b;
//           Kleene c = a | b;
//           Kleene c = ~a;
//
// Inputs:
//           a - a Kleene value
//           b - a Kleene value
//
// Outputs:
//           c - the conjunction, disjunction or negation
//
// See also: and_, or_, not_

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/kleene.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// ========================================  operator&  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The conjunction of two Kleene values.
Kleene operator&(Kleene a, Kleene b) { return and_(a, b); }


// ========================================  operator|  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The disjunction of two Kleene values.
Kleene operator|(Kleene a, Kleene b) { return or_(a, b); }


// ========================================  operator~  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The negation of a Kleene value.
Kleene operator~(Kleene a) { return not_(a); }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
