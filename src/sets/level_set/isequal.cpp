// isequal - whether two level sets have the same constraints
//
// After compact, both have the same dimension and number of constraints, and every constraint of
// one has an equal one of its own in the other: the same comparison and the same function of the
// same states (tensor::isequal); the states keep their indices (docs/cora-differences.md).
// Sets written by different functions of the same zero set (f and 2 f) are not equal.
//
// Syntax:
//           bool res = ls.isequal(other);
//           bool res = ls.isequal(other, tol);
//
// Inputs:
//           ls - a level set
//           other - a level set
//           tol - the tolerance of the numbers in the functions; optional, default: the repository
//             tolerance
//
// Outputs:
//           res - whether the constraints are equal
//
// See also: LevelSet::compact

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/level_set/level_set.h"

#include <cstddef>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every constraint of a has an equal one of its own in b: the comparison and the function.
bool aux_matched(const LevelSet &a, const LevelSet &b, double tol) {
    std::vector<bool> used(b.equations().size(), false);
    for (std::size_t i = 0; i < a.equations().size(); ++i) {
        // the first unused constraint of b that agrees
        std::size_t j = 0;
        while (j < used.size() && (used[j] || a.comp_ops()[i] != b.comp_ops()[j] ||
                                   !tensor::isequal({a.equations()[i]}, {b.equations()[j]}, tol))) {
            ++j;
        }
        if (j == used.size()) {
            return false;
        }
        used[j] = true;
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LevelSet::isequal(const LevelSet &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg);
    // 2. both without a redundant constraint
    const LevelSet a = compacted(tol), b = other.compacted(tol);
    // 3. the same dimension, as many constraints, and a match for each
    return dim() == other.dim() && a.num_equations() == b.num_equations() && aux_matched(a, b, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
