// contains - whether a level set contains points or an interval
//
// A constraint is compared with 0 over the whole box, without a tolerance: '<' needs the upper
// bound of f_i below 0, '<=' needs it at most 0, and '==' needs both bounds at 0. A point is the
// box with equal ends. So true is certain and false says nothing; a box on which f_i is not
// certainly defined is not contained (fun_han). The empty interval is contained. Each point has a
// flag of its own. Raises Error::dimension_mismatch if the last dimension of the points is not n,
// or if the interval is not a single interval of dimension n. Data that is not finite is refused
// (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           mask = L.contains(points);
//           mask = L.contains(points, tol);
//           mask = L.contains(points, method);
//           mask = L.contains(points, method, tol);
//           b = L.contains(I, method, tol);
//
// Inputs:
//           L - a level set of dimension n
//           points - points (..., N, n), or one point (n)
//           I - a single interval of dimension n
//           method - how containment is decided (optional):
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the level set has one algorithm
//           tol - not used (a comparison with a tolerance proves nothing); optional
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n): whether it
//             satisfies every constraint
//           b - whether the interval satisfies every constraint
//
// See also: is_intersecting, fun_han

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/contains_.m
// CORALean: HybridDynamics/Operations/LevelSetContainsBoxFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/level_set/private/priv_bounds.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the values [lo, hi] of a constraint over a box all satisfy the comparison, without a
/// tolerance.
bool aux_box_holds(CompOp op, double lo, double hi) {
    switch (op) {
    case CompOp::le:
        return hi <= 0;
    case CompOp::lt:
        return hi < 0;
    case CompOp::eq:
        return hi <= 0 && lo >= 0;
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}

/// Whether every constraint of L holds on the whole box.
bool aux_all_hold(const LevelSet &L, const Interval &I) {
    const auto [lo, hi] = priv_level_bounds(L.equations(), I);
    priv_check_points(Tensor::like(I.inf(), lo, {int64_t(lo.size())}));
    priv_check_points(Tensor::like(I.inf(), hi, {int64_t(hi.size())}));
    for (std::size_t i = 0; i < L.comp_ops().size(); ++i) {
        if (!aux_box_holds(L.comp_ops()[i], lo[i], hi[i])) {
            return false;
        }
    }
    return true;
}


// Points ------------------------------------------------------------------------------------------

/// The flags of the points (..., n) of the level set L, one per point: 1 where every constraint
/// holds at it. A point is the box with equal ends.
std::vector<double> aux_point_flags(const LevelSet &L, const Tensor &points) {
    const std::vector<double> p = points.data();
    const std::size_t n = std::size_t(L.dim()), count = p.size() / n;
    std::vector<double> flags(count, 0.0);
    for (std::size_t j = 0; j < count; ++j) {
        const std::vector<double> x(p.begin() + std::ptrdiff_t(j * n),
                                    p.begin() + std::ptrdiff_t((j + 1) * n));
        const Tensor at = Tensor::like(points, x, {L.dim()});
        flags[j] = aux_all_hold(L, Interval(at, at)) ? 1.0 : 0.0;
    }
    return flags;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::contains are wrong.
void aux_check_inputs(const LevelSet &self, const Tol &tol_arg, const Tensor &points) {
    check_tol(tol_arg, points.dtype());
    if (!(is_vector(points, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(points.shape()));
    }
}

/// Raises if the inputs of LevelSet::contains are wrong.
void aux_check_inputs(const LevelSet &self, const Tol &tol_arg, const Interval &I) {
    check_tol(tol_arg, I.inf().dtype());
    if (!(I.elem_rank() == 1 && I.inf().ndim() == 1 && I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be a single interval of " +
                                                 std::to_string(self.dim()) + " states");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask LevelSet::contains(const Tensor &points, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, points);
    }

    // 1. the points are finite; the tolerance is not used: a comparison with one proves nothing
    priv_finite_tol(tol_arg, points.dtype(), points);
    // 2. the shape of the flags: that of the points
    Shape batch = points.shape();
    // 3. without the entries of a point
    batch.pop_back();
    // 4. a flag per point: every constraint holds
    const std::vector<double> flags = aux_point_flags(*this, points);
    // 5. the mask
    return Mask(Tensor::like(points, flags, batch));
}

bool LevelSet::contains(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, I);
    }

    // 1. the bounds are finite; the tolerance is not used
    priv_finite_tol(tol_arg, I.inf().dtype(), I);

    // 2. empty: contained; else every constraint over the whole box
    return I.is_empty() || aux_all_hold(*this, I);
}

Mask LevelSet::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
