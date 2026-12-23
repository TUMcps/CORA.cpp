// contains - whether a level set contains points or an interval
//
// Points: every point must satisfy every constraint, the value v of f_i being compared with tol:
// '<' needs v < tol, '<=' needs v < tol or v within the repository tolerance of tol, '==' needs |v|
// < tol or |v| within that tolerance of tol. An interval: f_i is evaluated over it, so true is
// certain and false says nothing; '<' needs the upper bound below 0, '<=' needs it below 0 up to
// tol, '==' needs both bounds within tol of 0 (docs/cora-differences.md). The empty interval is
// contained. Each point has a flag of its own. Raises Error::dimension_mismatch if the last
// dimension of the points is not n, or if the interval is not a single interval of dimension n.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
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
//           tol - the tolerance of the comparisons, as above; optional, default: the repository
//             tolerance (docs/architecture.md)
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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the value v of a constraint with the comparison op holds at a point.
bool aux_point_holds(CompOp op, double v, double tol) {
    switch (op) {
    case CompOp::le:
        return v < tol || within_tol(v, tol);
    case CompOp::lt:
        return v < tol;
    case CompOp::eq:
        return std::abs(v) < tol || within_tol(std::abs(v), tol);
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}

/// Whether the values [lo, hi] of a constraint over an interval all satisfy the comparison.
bool aux_box_holds(CompOp op, double lo, double hi, double tol) {
    switch (op) {
    case CompOp::le:
        return hi < 0 || within_tol(hi, 0.0, tol);
    case CompOp::lt:
        return hi < 0;
    case CompOp::eq:
        return within_tol(lo, 0.0, tol) && within_tol(hi, 0.0, tol);
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}


// Points ------------------------------------------------------------------------------------------

/// The flags of the points (..., n) of the level set L, one per point: 1 where every constraint
/// holds at it.
std::vector<double> aux_point_flags(const LevelSet &L, const Tensor &points, double tol) {
    // the values per point (rows) and constraint (columns), row-major
    const Tensor values = L.fun_han(points);
    priv_check_points(values);
    const std::vector<double> v = values.data();
    // number of points and of constraints
    const std::size_t m = L.comp_ops().size(), count = std::size_t(points.numel() / L.dim());
    std::vector<double> flags(count, 1.0);
    // every constraint at every point
    for (std::size_t j = 0; j < count; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            if (!aux_point_holds(L.comp_ops()[i], v[j * m + i], tol)) {
                flags[j] = 0.0;
            }
        }
    }
    return flags;
}


/// The values of the constraints over I, refused where they are NaN.
Interval aux_finite_values(const LevelSet &L, const Interval &I) {
    const Interval F = L.fun_han(I);
    priv_check_data(F);
    return F;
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

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, points.dtype(), points);
    // 2. the shape of the flags: that of the points
    Shape batch = points.shape();
    // 3. without the entries of a point
    batch.pop_back();
    // 4. a flag per point: every constraint holds
    const std::vector<double> flags = aux_point_flags(*this, points, tol);
    // 5. the mask
    return Mask(Tensor::like(points, flags, batch));
}

bool LevelSet::contains(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, I);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, I.inf().dtype(), I);

    // 2. empty: contained
    if (I.is_empty()) {
        return true;
    }
    // 3. the values of the constraints over the interval, per row
    const Interval F = aux_finite_values(*this, I);
    // 4. the bounds of the constraints
    const std::vector<double> lo = F.inf().data(), hi = F.sup().data();
    // 5. every constraint
    for (std::size_t i = 0; i < eq_.size(); ++i) {
        if (!aux_box_holds(ops_[i], lo[i], hi[i], tol)) {
            return false;
        }
    }
    // 6. contained
    return true;
}

Mask LevelSet::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
