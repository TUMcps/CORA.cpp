// get_subset - a constrained polynomial zonotope with one factor restricted to a sub-interval
//
// The factor id becomes cen + rad a, a in [-1, 1], for the center cen and the half-width rad of
// val. Every generator and every monomial of the constraint that uses the factor is expanded
// binomially in a, one column per power; nothing is merged (compact merges).
//
// Syntax:
//           S = cPZ.get_subset(id, val);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           id - the identifier of a factor of the set (Error::wrong_value otherwise)
//           val - one nonempty interval inside [-1, 1] (Error::wrong_value otherwise)
//
// Outputs:
//           S - the subset where the factor lies in val
//
// See also: split_dep_factor

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/getSubset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::get_subset are wrong.
void aux_check_inputs(const ConPolyZono &self, int64_t id, const Interval &val) {
    const int64_t k = priv_find_id(self.ids(), id);
    if (!(k >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "get_subset: " + std::to_string(id) + " is not an identifier of the set");
    }
    if (!(!val.is_empty() && val.inf().numel() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("get_subset: val must be one nonempty interval"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::get_subset(int64_t id, const Interval &val) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, id, val);
    }

    // 1. the position of the factor
    const int64_t k = priv_find_id(ids(), id);

    // 2. the ends of the interval
    const double lo = val.inf().item(), hi = val.sup().item();
    // 3. its center and radius
    const double cen = (hi + lo) * 0.5, rad = (hi - lo) * 0.5;
    // 4. the generators with the factor replaced
    const ExpandedColumns x =
        priv_get_subset_expand(generators(), exponents(), std::size_t(k), cen, rad);
    // 5. the subset, with the constraints replaced too
    return {PolyZonotope(c(), x.G, independent_generators(), x.E, ids(), detail::Verbatim{}),
            cons_.get_subset(k, cen, rad)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
