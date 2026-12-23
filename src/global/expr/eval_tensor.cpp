// eval_tensor - the values of expressions at a point of tensors
//
// Evaluates elementwise: x holds one tensor per variable, all of one shape, and so is every value,
// so one call handles a whole batch of points. One evaluator serves all expressions, so a
// subexpression that they share (derivatives share their operands) is evaluated once. A product or
// a quotient with a constant scales the other operand (x / c is x times 1 / c). The constants take
// the shape of the first variable. A variable that x does not give raises Error::wrong_value.
//
// Syntax:
//           v = f.eval_tensor(x);
//           V = Expr::eval_tensor(fs, x);
//
// Inputs:
//           f - an expression
//           fs - a list of expressions
//           x - the point, one tensor (...) per variable; all of one shape
//
// Outputs:
//           v - the value of f (...), the shape of the tensors in x
//           V - one tensor per expression of fs (...), the shape of the tensors in x
//
// See also: eval, eval_matrix, enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/evalPoint

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_evaluator.h"
#include "global/expr/private/priv_prototype.h"

#include <cmath>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// One evaluator for all, so that its table holds the subexpressions they share.
std::vector<Tensor> Expr::eval_tensor(const std::vector<Expr> &exprs,
                                      const std::vector<Tensor> &x) {
    // 1. a tensor like the points
    const Tensor like = priv_prototype(x);
    // 2. the evaluator, which shares what two expressions have in common
    Evaluator<Tensor> evaluate{x, like};
    // 3. the values
    std::vector<Tensor> out;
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
