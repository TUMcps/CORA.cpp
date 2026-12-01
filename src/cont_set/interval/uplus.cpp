// uplus - the unary plus of a box, as CORA's interval.uplus
//
// Syntax:
//           Interval R = I.uplus();   Interval R = +I;
//
// Inputs:
//           -
//
// Outputs:
//           R - the box itself
//
// See also: uminus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::uplus() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return *this;
}

Set Interval::uplus_impl() const { return uplus(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
