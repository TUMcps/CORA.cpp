// third_order_enclosure - boxes that contain the third derivatives of f over a box
//
// For every component i and triple of variables (j, k, l) of z = (x, u), a range that contains d3
// f_i / dz_j dz_k dz_l over the box, by interval arithmetic. The derivative is symmetric in j, k
// and l, so each set of three indices is derived once, on the first call. An entry that is
// identically 0 is skipped (none).
//
// Error::dimension_mismatch is raised if x or u is no column of the system's dimension (with checks
// on).
//
// Syntax:
//           T = sys.third_order_enclosure(x);
//           T = sys.third_order_enclosure(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the box of the states, bounds (n, 1)
//           u - the box of the inputs, bounds (m, 1); none for a system without inputs
//
// Outputs:
//           T - r (n + m)^3 optional ranges, row-major over (i, j, k, l), each with bounds (1, 1)
//
// See also: hessian_enclosure

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h" // IWYU pragma: keep
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The third derivatives T (i, j, k, l) of the outputs by the variables, from the Hessian: the six
/// orders of (j, k, l) share one expression.
void aux_third_derivatives(std::vector<Expr> &T, const std::vector<Expr> &hessian, int64_t r,
                           int64_t d) {
    T.assign(std::size_t(r * d * d * d), Expr(0.0));
    auto at = [d](int64_t i, const std::array<int64_t, 3> &p) {
        return std::size_t(((i * d + p[0]) * d + p[1]) * d + p[2]);
    };
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            for (int64_t k = j; k < d; ++k) {
                for (int64_t l = k; l < d; ++l) {
                    const Expr t = hessian[std::size_t((i * d + j) * d + k)].diff(int(l));
                    for (const std::array<int64_t, 3> &p :
                         {std::array<int64_t, 3>{j, k, l}, std::array<int64_t, 3>{j, l, k},
                          std::array<int64_t, 3>{k, j, l}, std::array<int64_t, 3>{k, l, j},
                          std::array<int64_t, 3>{l, j, k}, std::array<int64_t, 3>{l, k, j}}) {
                        T[at(i, p)] = t;
                    }
                }
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// T(i, j, k, l) is symmetric in j, k and l: each set of three indices is derived once.
std::vector<std::optional<Range>>
NonlinearSys::third_order_enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point("third_order_enclosure", x.lo,
                       u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the number of variables: states and inputs
    const int64_t d = n_ + m_;
    // 2. the third derivatives, once
    std::call_once(third_->once, [&] { aux_third_derivatives(third_->T, hessian_, r_, d); });
    // 3. the enclosure of the nonzero ones
    return Expr::enclose_nonzero(third_->T, variables(x, u));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
