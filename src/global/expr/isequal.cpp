// isequal - whether two lists of expressions describe the same functions
//
// The lists have one length and each pair agrees: at tol 0 with a proof (same_function); at a
// positive one by its tree (constants up to tol), else by its values at random points, drawn with a
// fixed seed. The values are compared up to the larger of tol and the rounding allowance 1e-8; a
// pair without a single point where both are finite is not equal unless its trees are.
//
// Syntax:
//           bool res = tensor::isequal(f, g, tol);
//
// Inputs:
//           f - expressions of the variables
//           g - expressions of the same variables
//           tol - the tolerance of the constants and values, absolute or relative; 0: only what
//             is proved to be equal
//
// Outputs:
//           res - whether the two lists are equal
//
// See also: same_function, NonlinearSys::isequal, LevelSet::isequal

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB compares symbolic expressions with simplify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/expr/same_function.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether an operation has two operands.
bool aux_binary(ExprOp op) {
    return op == ExprOp::add || op == ExprOp::sub || op == ExprOp::mul || op == ExprOp::div;
}

/// Whether two trees are the same, their constants up to tol.
bool aux_same_tree(const Expr &f, const Expr &g, double tol) {
    if (f.id() == g.id()) {
        return true;
    }
    const ExprView a = f.view(), b = g.view();
    if (a.op != b.op) {
        return false;
    }
    // the leaves
    if (a.op == ExprOp::constant) {
        return within_tol(a.value, b.value, tol);
    }
    if (a.op == ExprOp::var) {
        return a.index == b.index;
    }
    // the powers keep their exponent beside the operand
    if ((a.op == ExprOp::pow && a.index != b.index) ||
        (a.op == ExprOp::rpow && !within_tol(a.value, b.value, tol))) {
        return false;
    }
    return aux_same_tree(a.a, b.a, tol) && (!aux_binary(a.op) || aux_same_tree(a.b, b.b, tol));
}

/// The number of variables that the tree reads, at least `count`.
int aux_variables(const Expr &f, int count) {
    const ExprView v = f.view();
    if (v.op == ExprOp::var) {
        return std::max(count, v.index + 1);
    }
    if (v.op == ExprOp::constant) {
        return count;
    }
    count = aux_variables(v.a, count);
    return aux_binary(v.op) ? aux_variables(v.b, count) : count;
}

/// Whether two functions of n variables agree at random points.
bool aux_same_values(const Expr &f, const Expr &g, int n, double tol) {
    constexpr int kPoints = 200;
    Rng rng(kSeed);
    std::vector<double> x(static_cast<std::size_t>(n));
    bool seen = false;
    for (int k = 0; k < kPoints; ++k) {
        rng.normal(x.data(), x.size(), 1.0);
        const double a = f.eval(x), b = g.eval(x);
        if (std::isnan(a) && std::isnan(b)) {
            continue;
        }
        if (!within_tol(a, b, std::max(tol, numerics::kSameFunction))) {
            return false;
        }
        seen = true;
    }
    return seen;
}

/// Whether a pair agrees: with a proof at tol 0, else by its tree or its values.
bool aux_equal(const Expr &f, const Expr &g, double tol) {
    if (tol == 0) {
        return same_function(f, g);
    }
    const int n = aux_variables(g, aux_variables(f, 0));
    return aux_same_tree(f, g, tol) || aux_same_values(f, g, n, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool isequal(const std::vector<Expr> &f, const std::vector<Expr> &g, double tol) {
    // 1. one function per component
    if (f.size() != g.size()) {
        return false;
    }
    // 2. every pair
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (!aux_equal(f[i], g[i], tol)) {
            return false;
        }
    }
    // 3. all pairs agree
    return true;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
