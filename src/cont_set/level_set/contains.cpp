// contains - whether a level set contains points or a box, as CORA's levelSet.contains_
//
// Points: every constraint must hold, f < tol and f <= tol up to within_tol for '<' and '<=', and
// |f| <= tol for '==' (CORA compares with tol, not with 0). A box: the constraints are evaluated
// over it (interval arithmetic), so true is certain and false says nothing. A '<=' row needs
// sup f below 0 up to within_tol, a '<' row sup f < 0, an '==' row inf f and sup f both within
// tol of 0. CORA tests an '==' row of a multi-constraint set like a '<' row (sup f < 0), which
// accepts a box where f is nonzero, and throws noops for a single '==' set; here an '==' row is
// decided as stated (docs/cora-differences.md). The empty box is contained in every level set.
//
// Syntax:
//           res = ls.contains(points);
//           res = ls.contains(points, tol);
//           res = ls.contains(points, method);
//           res = ls.contains(points, method, tol);
//           res = ls.contains(I);
//           res = ls.contains(I, tol);
//           res = ls.contains(I, method);
//           res = ls.contains(I, method, tol);
//
// Inputs:
//           points - states as rows (..., n)
//           I - a box (n)
//           tol - the tolerance
//           method - a string
//
// Outputs:
//           res - true if all points (the box) satisfy every constraint
//
// See also: is_intersecting, fun_han

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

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
    CORA_FAIL(Error::report_to_dev, "contains: an unknown comparison");
}

/// Whether the values [lo, hi] of a constraint over a box all satisfy the comparison.
bool aux_box_holds(CompOp op, double lo, double hi, double tol) {
    switch (op) {
    case CompOp::le:
        return hi < 0 || within_tol(hi, 0.0, tol);
    case CompOp::lt:
        return hi < 0;
    case CompOp::eq:
        return within_tol(lo, 0.0, tol) && within_tol(hi, 0.0, tol);
    }
    CORA_FAIL(Error::report_to_dev, "contains: an unknown comparison");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::contains are wrong.
void aux_check_inputs(const LevelSet &self, const Tol &tol_arg, const Tensor &points) {
    check_tol(tol_arg, points.dtype(), "contains");
    if (!(is_vector(points, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "contains: the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(points.shape()));
    }
}

/// Raises if the inputs of LevelSet::contains are wrong.
void aux_check_inputs(const LevelSet &self, const Tol &tol_arg, const Interval &I) {
    check_tol(tol_arg, I.inf().dtype(), "contains");
    if (!(I.elem_rank() == 1 && I.inf().ndim() == 1 && I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the box must be a single box of " +
                                                 std::to_string(self.dim()) + " states");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LevelSet::contains(const Tensor &points, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, points);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, points.dtype());
    // 2. the values of the constraints

    // 3. the values per point (rows) and constraint (columns), row-major
    const std::vector<double> v = fun_han(points).data();
    // 4. number of points
    const std::size_t m = eq_.size(), count = m == 0 ? 0 : v.size() / m;
    // 5. every constraint at every point
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            if (!aux_point_holds(ops_[i], v[j * m + i], tol)) {
                return false;
            }
        }
    }
    // 6. contained
    return true;
}

bool LevelSet::contains(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, I);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, I.inf().dtype());

    // 2. empty: contained
    if (I.is_empty()) {
        return true;
    }
    // 3. the values of the constraints over the box, per row
    const Interval F = fun_han(I);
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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
