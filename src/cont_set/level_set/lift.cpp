// lift - a level set in a space of more dimensions
//
// State j of the set becomes state dims[j] of the N states; the other states do not occur in the
// constraints, so they are free. The expressions are rebuilt with the renamed variables.
//
// Syntax:
//           R = L.lift(N, dims);
//
// Inputs:
//           L - a level set of dimension n
//           N - the dimension of the space, N >= n
//           dims - the coordinates (0-based) of the n states of L in the larger space, n entries
//
// Outputs:
//           R - the level set of N states
//
// See also: complement

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The renaming ------------------------------------------------------------------------------------

using Memo = std::unordered_map<const void *, Expr>;

/// The expression with state j renamed to state dims[j].
Expr aux_rename(const Expr &e, const std::vector<int64_t> &dims, Memo &memo) {
    if (const auto it = memo.find(e.id()); it != memo.end()) {
        return it->second;
    }
    const ExprView v = e.view();
    // a leaf is rebuilt, an operation from its renamed operands
    Expr out(0.0);
    if (v.op == ExprOp::constant) {
        out = Expr(v.value);
    } else if (v.op == ExprOp::var) {
        out = Expr::var(int(dims[std::size_t(v.index)]));
    } else {
        const Expr a = aux_rename(v.a, dims, memo);
        // the second operand exists only for the binary operations
        switch (v.op) {
        case ExprOp::add:
            out = a + aux_rename(v.b, dims, memo);
            break;
        case ExprOp::sub:
            out = a - aux_rename(v.b, dims, memo);
            break;
        // products and quotients rename both operands too
        case ExprOp::mul:
            out = a * aux_rename(v.b, dims, memo);
            break;
        case ExprOp::div:
            out = a / aux_rename(v.b, dims, memo);
            break;
        // the unary operations keep their exponent or argument
        case ExprOp::neg:
            out = -a;
            break;
        case ExprOp::pow:
            out = pow(a, v.index);
            break;
        case ExprOp::rpow:
            out = pow(a, v.value);
            break;
        // the transcendental functions rename their argument
        case ExprOp::sin:
        case ExprOp::cos:
        case ExprOp::tan:
        case ExprOp::exp:
        // the logarithm, the inverse and the hyperbolic functions
        case ExprOp::log:
        case ExprOp::asin:
        case ExprOp::acos:
        case ExprOp::atan:
        case ExprOp::sinh:
        case ExprOp::cosh:
        case ExprOp::tanh:
        case ExprOp::asinh:
        case ExprOp::acosh:
        case ExprOp::atanh:
            out = Expr::function(v.op, a);
            break;
        default:
            CORA_FAIL(Error::report_to_dev, "lift: an expression node of an unknown operation");
        }
    }
    memo.emplace(e.id(), out);
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The lift ----------------------------------------------------------------------------------------

Set LevelSet::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. the renamed variables
    Memo memo;
    // 2. the constraints
    std::vector<Expr> eq;
    // 3. room
    eq.reserve(eq_.size());
    // 4. each renamed
    for (const Expr &f : eq_) {
        eq.push_back(aux_rename(f, proj, memo));
    }
    // 5. the lifted set
    return LevelSet(std::move(eq), N, ops_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
