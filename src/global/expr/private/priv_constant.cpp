// priv_constant - a helper of the functions of Expr that several files share
//
// See also: priv_constant.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_constant.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// A tensor of the shape and backend of `like` filled with `value`; without `like` (a constant
/// with no state to follow), a 1x1 one on the current backend.
CORA_FROM_NUMBERS Tensor priv_constant(const Tensor &like, double value) {
    if (!like.defined()) {
        return Tensor::from_data({value}, {1, 1});
    }
    return like.full_like(like.shape(), value);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
