// enclose - the enclose of Expr
//
// Syntax:
//           res = e.enclose(x);
//           res = Expr::enclose(exprs, x);
//
// Inputs:
//           e - the expression
//           x - a std::vector<Range>
//           exprs - a list of Expr
//
// Outputs:
//           res - a Range
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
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
