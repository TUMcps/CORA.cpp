// get_subset - the set at a factor restricted to a sub-box, as CORA's getSubset
//
// The factor id becomes cen + rad a, cen and rad the center and the half-width of val: every
// generator and every monomial of the constraint is expanded binomially in a (CORALean's
// getSubset), one column per power, nothing merged (compact merges them).
//
// Syntax:
//           S = cPZ.get_subset(id, val);
//
// Inputs:
//           id - an identifier of the set
//           val - a box (1) in [-1, 1]
//
// Outputs:
//           S - the subset
//
// See also: con_poly_zono.h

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
