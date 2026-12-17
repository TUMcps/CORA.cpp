// level_set - the class of level sets defined by expressions of the state
//
//           L = { x in R^n | f_i(x) ~_i 0, i = 1..m },  ~_i in {<=, <, ==}
//
// The functions f_i are expressions of the state (Expr), each with one comparison; all constraints
// must hold. The partial derivatives are formed once, for the contractors and the guard methods. An
// operation that needs the range of f_i over an interval evaluates the expression over it, so the
// range is an enclosure. The set has no interval, center, support function, vertices or random
// points (Error::noops). What is not available is listed in docs/cora-differences.md.
//
// Syntax:
//           LevelSet L(eq, n, ops);
//           LevelSet L(f, n, op);
//           LevelSet L(E);
//           LevelSet L = LevelSet::empty(n);
//           LevelSet L = LevelSet::inf(n);
//
// Inputs:
//           eq - the functions f_i, one expression of the states 0..n-1 each, at least one
//           f - the function f, one expression of the states 0..n-1
//           n - the number of states
//           ops - the comparison of each f_i: CompOp::le (<=), CompOp::lt (<), CompOp::eq (==)
//           op - the comparison of f
//           E - an ellipsoid of dimension n, single, with Q positive definite
//
// Outputs:
//           L - the level set; the empty one (the constraint 1 <= 0); the whole space (the
//             constraint -1 <= 0)
//
// See also: cora/global/expr.h, cora/sets/cont_set/cont_set.h, cora/sets/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/levelSet.m
// CORA: contSet/@levelSet/dim.m
// CORA: contSet/@levelSet/empty.m
// CORA: contSet/@levelSet/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/dimension_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest state index that the expression names (-1 for none); shared subtrees count once.
int aux_max_var(const Expr &e, std::unordered_set<const void *> &seen) {
    if (!seen.insert(e.id()).second) {
        return -1;
    }
    const ExprView v = e.view();
    if (v.op == ExprOp::var) {
        return v.index;
    }
    if (v.op == ExprOp::constant) {
        return -1;
    }
    int m = aux_max_var(v.a, seen);
    // only the binary operations have a second operand
    if (v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul || v.op == ExprOp::div) {
        m = std::max(m, aux_max_var(v.b, seen));
    }
    return m;
}

/// The first reason the constraints are refused, or "".
std::string aux_check_inputs(const std::vector<Expr> &eq, int64_t n, std::size_t ops) {
    if (eq.empty()) {
        return "at least one constraint is needed";
    }
    if (eq.size() != ops) {
        return "there are " + std::to_string(eq.size()) + " constraints but " +
               std::to_string(ops) + " comparisons";
    }
    for (const Expr &f : eq) {
        std::unordered_set<const void *> seen;
        if (aux_max_var(f, seen) >= n) {
            return "a constraint names a state beyond the " + std::to_string(n) + " states";
        }
    }
    return "";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::LevelSet are wrong.
void aux_check_inputs(const std::vector<Expr> &eq_, int64_t n, const std::vector<CompOp> &ops_) {
    const std::string why = aux_check_inputs(eq_, n, ops_.size());
    if (!(why.empty())) {
        CORA_FAIL(Error::wrong_input_in_constructor, why);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet::LevelSet(std::vector<Expr> eq, int64_t n, std::vector<CompOp> ops)
    : DimensionSet(kClassId, n), eq_(std::move(eq)), ops_(std::move(ops)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(eq_, n, ops_);
    }

    // 1. d f_i / d x_j for every pair
    for (const Expr &f : eq_) {
        std::vector<Expr> row;
        row.reserve(std::size_t(n));
        for (int64_t j = 0; j < n; ++j) {
            row.push_back(f.diff(int(j)));
        }
        grad_.push_back(std::move(row));
    }
}

LevelSet::LevelSet(const Ellipsoid &E) : LevelSet(E.level_set()) {}

LevelSet::LevelSet(const Expr &eq, int64_t n, CompOp op)
    : LevelSet(std::vector<Expr>{eq}, n, {op}) {}

LevelSet LevelSet::empty(int64_t n) { return {Expr(1.0), n, CompOp::le}; }

LevelSet LevelSet::inf(int64_t n) { return {Expr(-1.0), n, CompOp::le}; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
