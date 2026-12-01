// enclose - the enclose of Expr
//
// Syntax:
//           res = obj.enclose(x);
//           res = Expr::enclose(exprs, x);
//           res = Expr::enclose(x);
//
// Inputs:
//           x - a std::vector<Range>
//           exprs - a list of Expr
//
// Outputs:
//           res - a Range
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

Range Expr::enclose(const std::vector<Range> &x) const {
    const Tensor like = priv_prototype(x);
    return Evaluator<Range>{x, like}(*this);
}

std::vector<Range> Expr::enclose(const std::vector<Expr> &exprs, const std::vector<Range> &x) {
    const Tensor like = priv_prototype(x);
    Evaluator<Range> evaluate{x, like};
    std::vector<Range> out;
    out.reserve(exprs.size());
    for (const Expr &e : exprs) out.push_back(evaluate(e));
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
