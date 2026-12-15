// operators - the operators of the four-valued values
//
// &, | and ~ call and_, or_ and not_.
//
// Syntax:
//           FourValued c = a & b;
//           FourValued c = a | b;
//           FourValued c = ~a;
//
// Inputs:
//           a - a four-valued value
//           b - a four-valued value
//
// Outputs:
//           c - the conjunction, disjunction or negation
//
// See also: and_, or_, not_

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/four_valued.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// ========================================  operator&  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The conjunction of two four-valued values.
FourValued operator&(FourValued a, FourValued b) { return and_(a, b); }


// ========================================  operator|  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The disjunction of two four-valued values.
FourValued operator|(FourValued a, FourValued b) { return or_(a, b); }


// ========================================  operator~  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The negation of a four-valued value.
FourValued operator~(FourValued a) { return not_(a); }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
