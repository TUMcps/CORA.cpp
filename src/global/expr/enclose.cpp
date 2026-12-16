// enclose - a range that contains every value of an expression over an interval
//
// Evaluates the expression on ranges (lo, hi) with interval arithmetic, one range per variable, all
// of one shape: a sum adds the bounds, a difference subtracts crosswise, a product takes the least
// and the greatest of the four products of the ends, a quotient multiplies by [1 / hi, 1 / lo] of
// the divisor, a power uses the monotony of the powers (an even one is 0 where the range holds 0),
// and the functions are as their files say. The bounds are computed with the tensor operations, so
// they are not rounded outward. A divisor range that holds 0 raises Error::out_of_domain, and a
// variable that x does not give Error::wrong_value. A subexpression that several expressions share
// is evaluated once. The enclosure is exact if every variable occurs once.
//
// Syntax:
//           R = f.enclose(x);
//           R = Expr::enclose(fs, x);
//
// Inputs:
//           f - an expression
//           fs - a list of expressions
//           x - the interval, one range per variable (...); all of one shape
//
// Outputs:
//           R - the range of f (...), the shape of the ranges in x; one range per expression of fs
//
// See also: eval_tensor, enclose_nonzero, diff

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_evaluator.h"
#include "global/expr/private/priv_prototype.h"

#include <cmath>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Range Expr::enclose(const std::vector<Range> &x) const {
    // 1. a tensor like the ranges
    const Tensor like = priv_prototype(x);
    // 2. evaluate the expression on the ranges
    return Evaluator<Range>{x, like}(*this);
}

std::vector<Range> Expr::enclose(const std::vector<Expr> &exprs, const std::vector<Range> &x) {
    // 1. a tensor like the ranges
    const Tensor like = priv_prototype(x);
    // 2. the evaluator, which shares what two expressions have in common
    Evaluator<Range> evaluate{x, like};
    // 3. the enclosures
    std::vector<Range> out;
    // 4. room for them
    out.reserve(exprs.size());
    // 5. each expression
    for (const Expr &e : exprs) {
        out.push_back(evaluate(e));
    }
    // 6. result
    return out;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
