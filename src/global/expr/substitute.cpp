// substitute - an expression with its variables replaced by expressions
//
// Variable i becomes values[i]; constants stay, and every operation is rebuilt on the substituted
// operands, so constants fold again. A subexpression shared by several nodes is substituted once.
//
// Raises Error::dimension_mismatch if a variable has no value.
//
// Syntax:
//           g = substitute(f, values);
//           gs = substitute(fs, values);
//
// Inputs:
//           f - an expression of the variables 0, 1, ...
//           fs - expressions of the variables 0, 1, ...
//           values - the expression of each variable, values[i] for variable i
//
// Outputs:
//           g - the expression f with variable i replaced by values[i]
//           gs - each expression of fs so
//
// See also: Expr, Expr::diff

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA substitutes with MATLAB's symbolic subs
// CORA.cpp: coracpp/expr/substitute
// CORALean: Global/ExprSubstituteFloat.lean: the composition where no fold rounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The substitution of the nodes, remembered per node so that a shared one is done once.
struct Substitution {
    const std::vector<Expr> &values;
    std::unordered_map<const void *, Expr> done = {};

    /// The node e with its variables replaced.
    Expr operator()(const Expr &e) {
        // a node seen before is not done again
        const auto found = done.find(e.id());
        if (found != done.end()) {
            return found->second;
        }
        Expr out = rebuild(e);
        done.emplace(e.id(), out);
        return out;
    }

    /// The node rebuilt on its substituted operands.
    Expr rebuild(const Expr &e) {
        const ExprView v = e.view();
        // a leaf is itself or its value, an operation is kept on the substituted operands
        switch (v.op) {
        case ExprOp::constant:
            return Expr(v.value);
        case ExprOp::var:
            return variable(v.index);
        case ExprOp::add:
            return (*this)(v.a) + (*this)(v.b);
        case ExprOp::sub:
            return (*this)(v.a) - (*this)(v.b);
        case ExprOp::mul:
            return (*this)(v.a) * (*this)(v.b);
        case ExprOp::div:
            return (*this)(v.a) / (*this)(v.b);
        // the unary operations and the powers
        case ExprOp::neg:
            return -(*this)(v.a);
        case ExprOp::pow:
            return pow((*this)(v.a), v.index);
        case ExprOp::rpow:
            return pow((*this)(v.a), v.value);
        default:
            return Expr::function(v.op, (*this)(v.a));
        }
    }

    /// The value of variable i.
    Expr variable(int i) const {
        if (!(std::size_t(i) < values.size())) {
            CORA_FAIL(Error::dimension_mismatch, "variable " + std::to_string(i) +
                                                     " has no value (" +
                                                     std::to_string(values.size()) + " given)");
        }
        return values[std::size_t(i)];
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

Expr substitute(const Expr &f, const std::vector<Expr> &values) {
    // 1. the expression rebuilt with the values of the variables
    Substitution s{values};
    return s(f);
}

std::vector<Expr> substitute(const std::vector<Expr> &fs, const std::vector<Expr> &values) {
    // 1. one substitution for all, so that the shared nodes are done once
    Substitution s{values};
    std::vector<Expr> out;
    out.reserve(fs.size());
    // 2. each expression
    for (const Expr &f : fs) {
        out.push_back(s(f));
    }
    // 3. the expressions
    return out;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
