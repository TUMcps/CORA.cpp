// contains - whether a polygon holds points
//
// A point is held if some vertex triangle of a piece holds it: a left turn a, b, c and the point on
// the inner side of each edge, at every ordered triple of vertices. A point on the boundary counts.
// Each point has a flag of its own. Only tol = 0 is available
// (Error::not_supported otherwise); the containment of sets is not. Raises
// Error::dimension_mismatch if the last dimension of the points is not 2.
//
// Syntax:
//           mask = pgon.contains(p);
//           mask = pgon.contains(p, tol);
//
// Inputs:
//           pgon - a polygon
//           p - points (..., N, 2), or one point (2)
//           tol - only 0 is available; optional, default: unset
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (2): whether it lies
//             in the polygon
//
// See also: is_intersecting, priv_piece_holds

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/contains_.m
// CORALean: ContSet/Polygon/Float/Operations/ContainsPoint.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::contains are wrong.
void aux_check_inputs(const Tensor &p, const Tol &tol) {
    if (!(p.defined() && p.ndim() >= 1 && p.size(-1) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("contains: the points must be (..., 2)"));
    }
    if (!(!tol || *tol == 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("contains: only tol = 0 is supported, as in CORALean"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Polygon::contains(const Tensor &p, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, tol);
    }

    // 1. the pieces
    const std::vector<Piece> hosts = priv_hosts(*this);
    // 2. the points
    const std::vector<double> x = p.data();
    // 3. the shape of the flags: that of the points without their last axis
    Shape batch = p.shape();
    // 4. without the two coordinates of a point
    batch.pop_back();
    // 5. a flag per point
    std::vector<double> flags(x.size() / 2, 0.0);
    // 6. a point is in if some piece holds it
    for (std::size_t r = 0; r < flags.size(); ++r) {
        for (const Piece &v : hosts) {
            if (priv_piece_holds(v, {x[2 * r], x[2 * r + 1]})) {
                flags[r] = 1.0;
            }
        }
    }
    // 7. the mask
    return Mask(Tensor::like(p, flags, batch));
}

Mask Polygon::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the method is checked, the polygon has one algorithm
    detail::check_predicate_method(method, "contains");
    // 2. the points
    return contains(p, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
