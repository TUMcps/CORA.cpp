// variables - the variables of NonlinearSys
//
// Syntax:
//           res = N.variables(x, u);
//           res = N.variables(x_range, u);
//
// Inputs:
//           x - a Tensor
//           u - a std::optional<Tensor>
//           x_range - a range
//
// Outputs:
//           res - a std::vector<Tensor>
//
// See also: nonlinear_sys

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> NonlinearSys::variables(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the columns of the states
    std::vector<Tensor> z = variable_columns(x);
    // 2. no inputs: the states
    if (m_ == 0) {
        return z;
    }
    // 3. the inputs
    Tensor U = *u;
    // 4. a single input column serves every point
    if (U.shape()[1] == 1 && x.shape()[1] != 1) {
        U = U.matmul(x.ones_like({1, x.shape()[1]}));
    }
    // 5. the inputs follow the states
    for (Tensor &column : variable_columns(U)) {
        z.push_back(std::move(column));
    }
    // 6. the variables
    return z;
}

std::vector<Range> NonlinearSys::variables(const Range &x, const std::optional<Range> &u) const {
    // 1. the bounds of the lower variables
    const std::vector<Tensor> lo = variables(x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    // 2. the bounds of the upper variables
    const std::vector<Tensor> hi = variables(x.hi, u ? std::optional<Tensor>(u->hi) : std::nullopt);
    // 3. the ranges
    std::vector<Range> out;
    // 4. room for one per variable
    out.reserve(lo.size());
    // 5. range of each variable
    for (std::size_t i = 0; i < lo.size(); ++i) {
        out.emplace_back(lo[i], hi[i]);
    }
    // 6. the ranges
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
