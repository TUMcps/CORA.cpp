// operators - the operators of Taylm
//
// See also: taylm

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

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
