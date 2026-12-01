// minus - a set shifted by a vector, as CORA's contSet.minus
//
// Syntax:
//           R = S.minus(p);   R = ContSet::minus(p, S);
//
// Inputs:
//           S - set of dimension n
//           p - a point (..., n)
//
// Outputs:
//           R - S + (-p) and -S + p; the Minkowski difference of two sets is mink_diff
//
// See also: mink_diff, Interval::minus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Set ContSet::minus(const Tensor &p) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_vector(p, dim()), Error::dimension_mismatch, [&] {
        return "minus: the point must be a vector of the set's dimension " + std::to_string(dim()) +
               ", got the shape " + shape_text(p.shape());
    });
    checks.hand_over();
    // end of input checks ---

    return translate_impl(-p);
}

Set ContSet::minus(const Tensor &p, const ContSet &S) {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_vector(p, S.dim()), Error::dimension_mismatch, [&] {
        return "minus: the point must be a vector of the set's dimension " +

               std::to_string(S.dim()) + ", got the shape " + shape_text(p.shape());
    });
    // -S + p: the matrix -I maps, the vector translates
    checks.hand_over();
    // end of input checks ---

    return S.linear_map_impl(-p.eye_like(S.dim()))->translate_impl(p);
}

Set ContSet::translate_impl(const Tensor &) const { priv_noops("minus", *this); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
