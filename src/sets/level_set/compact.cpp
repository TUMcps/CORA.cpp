// compact - the level set without a redundant constraint
//
// Two constraints of one function f, or of f and -f, become one: f <= 0 twice is f <= 0, f <= 0
// with f == 0 is f == 0, f <= 0 with -f <= 0 is f == 0, f < 0 with f == 0 is the empty set, and so
// on. Other level sets stay as they are.
//
// Syntax:
//           Set S = ls.compact();
//           Set S = ls.compact(method);
//           Set S = ls.compact(method, tol);
//
// Inputs:
//           ls - a level set
//           method - "all" (default)
//           tol - the tolerance of the comparison of the functions; optional
//
// Outputs:
//           S - a level set of the same points; LevelSet::empty(n) if there are none
//
// Guarantee: exact
//
// See also: LevelSet::isequal

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "global/expr/same_function.h"

#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparison of f that is left of `a` and `b` on the same f; none: the set is empty.
std::optional<CompOp> aux_both(CompOp a, CompOp b) {
    if (a == b) {
        return a;
    }
    if ((a == CompOp::lt && b == CompOp::eq) || (a == CompOp::eq && b == CompOp::lt)) {
        return std::nullopt;
    }
    return a == CompOp::lt || b == CompOp::lt ? CompOp::lt : CompOp::eq;
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet LevelSet::compacted(double tol) const {
    // check inputs
    InputChecks checks;

    // 1. only two constraints can be merged
    if (eq_.size() != 2) {
        return *this;
    }
    // 2. the two comparisons
    const CompOp a = ops_[0], b = ops_[1];
    // 3. the same function: the stricter comparison
    if (tensor::isequal({eq_[0]}, {eq_[1]}, tol)) {
        // none left: the empty set
        const std::optional<CompOp> op = aux_both(a, b);
        return op ? LevelSet(eq_[0], dim(), *op) : empty(dim());
    }
    // 4. opposite functions: f <= 0 and -f <= 0 is f == 0, a strict side leaves nothing
    if (tol == 0 ? tensor::opposite_function(eq_[0], eq_[1])
                 : tensor::isequal({eq_[0]}, {-eq_[1]}, tol)) {
        // the empty set or the equality
        return a == CompOp::lt || b == CompOp::lt ? empty(dim())
                                                  : LevelSet(eq_[0], dim(), CompOp::eq);
    }
    // 5. else as it is
    return *this;
}

std::optional<std::vector<std::string>> LevelSet::compact_methods_impl() const {
    // 1. CORA's one method
    return std::vector<std::string>{"all"};
}

Set LevelSet::compact_impl(const std::optional<std::string> & /*method*/, Tol tol) const {
    // 1. the one method at the tolerance
    return compacted(resolve_tol(tol));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
