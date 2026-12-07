// eval_tensor - the eval_tensor of Expr
//
// Syntax:
//           res = e.eval_tensor(x);
//           res = Expr::eval_tensor(exprs, x);
//
// Inputs:
//           e - the expression
//           exprs - a std::vector<Expr>
//           x - a std::vector<Tensor>
//
// Outputs:
//           res - a std::vector<Tensor>
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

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
