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
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> NonlinearSys::variables(const Tensor &x, const std::optional<Tensor> &u) const {
    std::vector<Tensor> z = variable_columns(x);
    if (m_ == 0) return z;
    // a single input column serves every point
    Tensor U = *u;
    if (U.shape()[1] == 1 && x.shape()[1] != 1) U = U.matmul(x.ones_like({1, x.shape()[1]}));
    for (Tensor &column : variable_columns(U)) z.push_back(std::move(column));
    return z;
}

std::vector<Range> NonlinearSys::variables(const Range &x, const std::optional<Range> &u) const {
    const std::vector<Tensor> lo = variables(x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    const std::vector<Tensor> hi = variables(x.hi, u ? std::optional<Tensor>(u->hi) : std::nullopt);
    std::vector<Range> out;
    out.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) out.emplace_back(lo[i], hi[i]);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
