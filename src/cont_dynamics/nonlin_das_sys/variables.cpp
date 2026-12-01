// variables - the variables of NonlinDASys
//
// Syntax:
//           res = N.variables(x, y, u);
//
// Inputs:
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//
// Outputs:
//           res - a std::vector<Tensor>
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of u (m, N) or (m, 1) as N columns wide, for the variables of N points.
Tensor aux_broadcast(const Tensor &u, int64_t points) {
    if (u.shape()[1] == 1 && points != 1) return u.matmul(u.ones_like({1, points}));
    return u;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> NonlinDASys::variables(const Tensor &x, const Tensor &y,
                                           const Tensor &u) const {
    std::vector<Tensor> z = variable_columns(x);
    for (Tensor &column : variable_columns(y)) z.push_back(std::move(column));
    if (m_ == 0) return z;
    // a single input column serves every point
    for (Tensor &column : variable_columns(aux_broadcast(u, x.shape()[1])))
        z.push_back(std::move(column));
    return z;
}

std::vector<Range> NonlinDASys::variables(const Range &x, const Range &y, const Range &u) const {
    const std::vector<Tensor> lo = variables(x.lo, y.lo, u.lo), hi = variables(x.hi, y.hi, u.hi);
    std::vector<Range> out;
    out.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) out.emplace_back(lo[i], hi[i]);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
