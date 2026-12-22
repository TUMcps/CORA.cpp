// is_intersecting - whether a level set may meet a set
//
// The set is replaced by its interval enclosure and the constraints are evaluated over it; every
// constraint must pass. '<' needs the lower bound of f below 0, '<=' needs it below 0 up to tol,
// '==' needs the lower bound below 0 and the upper bound above 0, each up to tol
// (docs/cora-differences.md). False is certain, true says nothing (the enclosure can be larger than
// the set). An empty set meets nothing. Raises Error::dimension_mismatch if the dimensions differ.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           b = L.is_intersecting(S);
//           b = L.is_intersecting(S, tol);
//           b = L.is_intersecting(S, method);
//           b = L.is_intersecting(S, method, tol);
//
// Inputs:
//           L - a level set of dimension n
//           S - a set of dimension n
//           method - how the test is decided:
//             "exact" (default)   by the interval enclosure of S
//             "approx"            the same as "exact": the level set has one algorithm
//           tol - the tolerance of the comparisons with 0; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - false if the interval enclosure of S and the level set are disjoint by this test
//
// See also: contains, fun_han
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/level_set/level_set.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether some point of an interval with the constraint values [lo, hi] can satisfy the
/// comparison.
bool aux_row_may_hold(CompOp op, double lo, double hi, double tol) {
    switch (op) {
    case CompOp::le:
        return lo < 0 || within_tol(lo, 0.0, tol);
    case CompOp::lt:
        return lo < 0;
    case CompOp::eq:
        return (hi > 0 || within_tol(hi, 0.0, tol)) && (lo < 0 || within_tol(lo, 0.0, tol));
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}


/// The values of the constraints over I, refused where they are NaN.
Interval aux_finite_values(const LevelSet &L, const Interval &I) {
    const Interval F = L.fun_han(I);
    priv_check_data(F);
    return F;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::is_intersecting are wrong.
void aux_check_inputs(const LevelSet &self, const Tol &tol_arg, const ContSet &S) {
    check_tol(tol_arg, S.interval().inf().dtype());
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LevelSet::is_intersecting(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, S);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, S.interval().inf().dtype(), S);

    // 2. the interval enclosure of the set
    const Interval I = S.interval();
    // 3. empty: no
    if (I.is_empty()) {
        return false;
    }
    // 4. the constraints over the interval
    const Interval F = aux_finite_values(*this, I);
    // 5. their bounds
    const std::vector<double> lo = F.inf().data(), hi = F.sup().data();
    // 6. every constraint
    for (std::size_t i = 0; i < eq_.size(); ++i) {
        if (!aux_row_may_hold(ops_[i], lo[i], hi[i], tol)) {
            return false;
        }
    }
    // 7. meets
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
