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
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_apply.h"
#include "global/expr/private/priv_bounds.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_evaluator.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_mask.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pi.h"
#include "global/expr/private/priv_pow.h"
#include "global/expr/private/priv_power.h"
#include "global/expr/private/priv_prototype.h"
#include "global/expr/private/priv_rpow.h"
#include "global/expr/private/priv_tan.h"
#include "global/expr/private/priv_trig.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// One evaluator for all, so that its table holds the subexpressions they share.
std::vector<Tensor> Expr::eval_tensor(const std::vector<Expr> &exprs,
                                      const std::vector<Tensor> &x) {
    const Tensor like = priv_prototype(x);
    Evaluator<Tensor> evaluate{x, like};
    std::vector<Tensor> out;
    out.reserve(exprs.size());
    for (const Expr &e : exprs) out.push_back(evaluate(e));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
