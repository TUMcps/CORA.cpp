// horzcat - intervals joined side by side, as CORA's interval.horzcat
//
// Nothing rounds (a number is a point interval, made by the caller).
//
// Syntax:
//           Interval I = Interval::horzcat({I1, I2, ...});
//
// Inputs:
//           Is - the intervals, which agree in the number of rows
//
// Outputs:
//           I - the bounds joined as columns
//
// See also: cat, cart_prod

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/horzcat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_join.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::horzcat(const std::vector<Interval> &Is) {
    detail::InputChecks checks; // ---
    CORA_CHECK(!Is.empty(), Error::wrong_value,
               [] { return std::string("horzcat: give at least one interval to join"); });
    for (const Interval &I : Is)
        CORA_CHECK(priv_joinable(Is[0], I, 2), Error::dimension_mismatch, [&] {
            return "horzcat: the bounds must agree in the rows, got the shapes " +
                   shape_text(Is[0].inf().shape()) + " and " + shape_text(I.inf().shape());
        });
    // end of input checks ---

    return priv_join(Is, 2);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
