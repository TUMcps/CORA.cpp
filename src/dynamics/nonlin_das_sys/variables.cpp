// variables - the variables of the expressions of f and g at points or over boxes
//
// The variables of the expressions are z = (x, y, u): the n states, then the p algebraic variables,
// then the m inputs. Each variable is the row of one entry over the N points, as a column (N, 1);
// one input column is repeated for all points.
//
// Syntax:
//           z = sys.variables(x, y, u);
//           z = sys.variables(X, Y, U);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the states, N points as columns (n, N)
//           y - the algebraic variables, N columns (p, N)
//           u - the inputs, N columns (m, N) or one column (m, 1); unused without inputs
//           X - the box of the states, bounds (n, N)
//           Y - the box of the algebraic variables, bounds (p, N)
//           U - the box of the inputs, bounds (m, N) or (m, 1)
//
// Outputs:
//           z - n + p + m values (N, 1), one per variable; n + p + m ranges with bounds (N, 1) for
//             boxes
//
// See also: dynamics_columns, hessian_enclosure

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORA.cpp: coracpp/nonlinDASys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of u (m, N) or (m, 1) as N columns wide, for the variables of N points.
Tensor aux_broadcast(const Tensor &u, int64_t points) {
    if (u.shape()[1] == 1 && points != 1) {
        return u.matmul(u.ones_like({1, points}));
    }
    return u;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> NonlinDASys::variables(const Tensor &x, const Tensor &y,
                                           const Tensor &u) const {
    // 1. the variables of the states
    std::vector<Tensor> z = variable_columns(x);
    // 2. those of the algebraic variables
    for (Tensor &column : variable_columns(y)) {
        z.push_back(std::move(column));
    }
    // 3. without inputs, those are all
    if (m_ == 0) {
        return z;
    }
    // 4. those of the inputs; a single input column serves every point
    for (Tensor &column : variable_columns(aux_broadcast(u, x.shape()[1]))) {
        z.push_back(std::move(column));
    }
    // 5. the variables
    return z;
}

std::vector<Range> NonlinDASys::variables(const Range &x, const Range &y, const Range &u) const {
    // 1. the variables of the lower and the upper bounds
    const std::vector<Tensor> lo = variables(x.lo, y.lo, u.lo), hi = variables(x.hi, y.hi, u.hi);
    // 2. the ranges
    std::vector<Range> out;
    // 3. the room for the ranges
    out.reserve(lo.size());
    // 4. the range of each variable
    for (std::size_t i = 0; i < lo.size(); ++i) {
        out.emplace_back(lo[i], hi[i]);
    }
    // 5. the ranges
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
