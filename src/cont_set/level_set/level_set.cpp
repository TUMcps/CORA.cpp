// level_set - the constructors of a level set, checked, as CORA's levelSet(eq, vars, compOp)
//
// The constraints are expressions of the states 0..n-1; each state a constraint names must exist.
// The partial derivatives are formed here, once (CORA forms them in the constructor as well).
// fun_han evaluates the constraints at points (CORA's funHan) or over a box.
//
// Syntax:
//           LevelSet ls(eq, n, ops);
//           LevelSet ls(f, n, op);
//
// Inputs:
//           eq - the constraints f_i
//           n - the number of states
//           ops - one comparison per f_i
//
// Outputs:
//           ls - the level set
//
// See also: contains, is_intersecting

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

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/dimension_set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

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
        CORA_FAIL(Error::wrong_input_in_constructor, "LevelSet: " + why);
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

LevelSet::LevelSet(const Expr &eq, int64_t n, CompOp op)
    : LevelSet(std::vector<Expr>{eq}, n, {op}) {}

LevelSet LevelSet::empty(int64_t n) { return {Expr(1.0), n, CompOp::le}; }

LevelSet LevelSet::inf(int64_t n) { return {Expr(-1.0), n, CompOp::le}; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
