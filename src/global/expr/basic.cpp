// basic - the small functions of Expr: accessors and shape queries
//
// See also: expr

// CORA.cpp only: the small members of the class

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

// =========================================  is_zero  ======================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// Whether the expression is the constant 0.
bool Expr::is_zero() const { return ExprMaker::is_const(*this, 0); }


// ==========================================  view  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The root of the tree for a walk over it: the operation, its constant (`value`: the number of a
/// constant, the real exponent of an rpow), its index (the variable of a var, the integer exponent
/// of a pow) and the operands `a` and `b` (empty where the operation has none).
ExprView Expr::view() const {
    const Node &n = *node_;
    return {n.op, n.value, n.index, n.a, n.b};
}


// =======================================  eval_tensor  ====================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// The first variable gives the constants their shape and backend.
Tensor Expr::eval_tensor(const std::vector<Tensor> &x) const {
    const Tensor like = priv_prototype(x);
    return Evaluator<Tensor>{x, like}(*this);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
