// operators - the operators of a Taylor model
//
// The sum, the difference, the negation, the product and the scaling by a number forward to plus,
// minus, uminus and times.
//
// Syntax:
//           T = A + B;
//           T = A - B;
//           T = -A;
//           T = A * B;
//           T = s * A;
//
// Inputs:
//           A - a Taylor model
//           B - a Taylor model over the same variables
//           s - the factor, a real number
//
// Outputs:
//           T - the sum, the difference, the negation, the product or the scaled model
//
// See also: plus, times

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The sum of two Taylor models.
Taylm operator+(const Taylm &a, const Taylm &b) { return a.plus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The difference of two Taylor models.
Taylm operator-(const Taylm &a, const Taylm &b) { return a.minus(b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The negated Taylor model.
Taylm operator-(const Taylm &a) { return a.uminus(); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The product of two Taylor models.
Taylm operator*(const Taylm &a, const Taylm &b) { return a.times(b); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

/// The Taylor model scaled by a number.
Taylm operator*(double s, const Taylm &a) { return a.times(s); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
