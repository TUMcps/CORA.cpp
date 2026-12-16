// operators - the operators of a formula of reachset temporal logic
//
// Each function has its own block below: & is and_, | is or_, and << prints to_string.
//
// See also: rtl.h

// CORA.cpp only: the operators of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/rtl.h"

#include <ostream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //


// ========================================  operator&  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The conjunction with another formula.
Rtl Rtl::operator&(const Rtl &other) const { return and_(other); }


// ========================================  operator|  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The disjunction with another formula.
Rtl Rtl::operator|(const Rtl &other) const { return or_(other); }


// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// Prints a formula.
std::ostream &operator<<(std::ostream &os, const Rtl &psi) { return os << psi.to_string(); }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
