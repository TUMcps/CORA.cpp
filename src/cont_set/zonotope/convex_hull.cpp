// convex_hull - a zonotope that contains the convex hull of a zonotope and another set
//
// The result is the enclosure of the two zonotopes, which is coarser than the hull.
//
// Syntax:
//           Zres = Z.convex_hull(Z2);
//           Zres = Z.convex_hull(I);
//           Zres = Z.convex_hull(p);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           I - an interval of dimension n
//           p - a point (n)
//
// Outputs:
//           Zres - Z.enclose(zonotope of Z2, I or p)
//
// See also: enclose, linear_combination

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::convex_hull are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2) {
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "convex_hull: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
}

/// Raises if the inputs of Zonotope::convex_hull are wrong.
void aux_check_inputs(const Zonotope &self, int64_t elem_rank, const Interval &I) {
    priv_check_box(self, I, "convex_hull", elem_rank == 1);
}

/// Raises if the inputs of Zonotope::convex_hull are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &p) {
    if (!(is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "convex_hull: the point must be a vector of the dimension " +
                      std::to_string(self.dim()) + " of the zonotope, got the shape " +
                      shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::convex_hull(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2);
    }

    // 1. enclosing zonotope
    return enclose(Z2);
}

Zonotope Zonotope::convex_hull(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, I);
    }

    // 1. an interval is the zonotope of its axis generators
    return enclose(I.zonotope());
}

Zonotope Zonotope::convex_hull(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. a point is the zonotope without generators
    return enclose(priv_zonotope_of_point(p));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
