// is_intersecting - whether a level set may meet a set
//
// The set is replaced by its interval enclosure and the constraints are evaluated over it; every
// constraint must pass: '<' needs the lower bound of f below 0, '<=' needs it at most tol, '=='
// needs the lower bound at most tol and the upper bound at least -tol (docs/cora-differences.md).
// Without a tol of the caller it is 0: the proven test (CORALean's decideBox), where false is
// certain and true says nothing (the enclosure can be larger than the set). A tol of the caller
// relaxes the comparisons; the proof does not cover that. An empty set meets nothing. Raises
// Error::dimension_mismatch if the dimensions differ. Data that is not finite is refused
// (Error::reach_set_explosion, priv_check_data).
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
//           tol - the relaxation of the comparisons with 0; optional, default: 0, the proven test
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
// CORALean: HybridDynamics/Operations/LevelSetIsIntersectingBoxFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/level_set/level_set.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/level_set/private/priv_bounds.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether some point of a box with the constraint values [lo, hi] can satisfy the comparison.
bool aux_row_may_hold(CompOp op, double lo, double hi, double tol) {
    switch (op) {
    case CompOp::le:
        return !(tol < lo);
    case CompOp::lt:
        return !(0 <= lo);
    case CompOp::eq:
        return !(tol < lo) && !(hi < -tol);
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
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

    // 1. finite data only; without a tolerance of the caller the test is the proven one
    priv_finite_tol(tol_arg, S.interval().inf().dtype(), S);
    const double tol = tol_arg.value_or(0.0);

    // 2. the interval enclosure of the set
    const Interval I = S.interval();
    // 3. empty: no
    if (I.is_empty()) {
        return false;
    }
    // 4. the constraints over the interval
    const auto [lo, hi] = priv_finite_level_bounds(eq_, I);
    // 5. every constraint
    for (std::size_t i = 0; i < eq_.size(); ++i) {
        if (!aux_row_may_hold(ops_[i], lo[i], hi[i], tol)) {
            return false;
        }
    }
    // 6. meets
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
