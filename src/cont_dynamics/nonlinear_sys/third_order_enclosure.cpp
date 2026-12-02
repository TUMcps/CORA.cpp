// third_order_enclosure - the third_order_enclosure of NonlinearSys
//
// Syntax:
//           res = N.third_order_enclosure(x);
//           res = N.third_order_enclosure(x, u);
//
// Inputs:
//           x - a Range
//           u - a std::optional<Range>
//
// Outputs:
//           res - a std::vector<std::optional<Range>>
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

// T(i, j, k, l) is symmetric in j, k and l: each set of three indices is derived once.
std::vector<std::optional<Range>>
NonlinearSys::third_order_enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on())
        validate_point("third_order_enclosure", x.lo,
                       u ? std::optional<Tensor>(u->lo) : std::nullopt);

    const int64_t d = n_ + m_;
    std::call_once(third_->once, [&] {
        std::vector<Expr> &T = third_->T;
        T.assign(std::size_t(r_ * d * d * d), Expr(0.0));
        auto at = [d](int64_t i, const std::array<int64_t, 3> &p) {
            return std::size_t(((i * d + p[0]) * d + p[1]) * d + p[2]);
        };
        for (int64_t i = 0; i < r_; ++i)
            for (int64_t j = 0; j < d; ++j)
                for (int64_t k = j; k < d; ++k)
                    for (int64_t l = k; l < d; ++l) {
                        // the six orders of (j, k, l) share the expression
                        const Expr t = hessian_[std::size_t((i * d + j) * d + k)].diff(int(l));
                        for (const std::array<int64_t, 3> &p :
                             {std::array<int64_t, 3>{j, k, l}, std::array<int64_t, 3>{j, l, k},
                              std::array<int64_t, 3>{k, j, l}, std::array<int64_t, 3>{k, l, j},
                              std::array<int64_t, 3>{l, j, k}, std::array<int64_t, 3>{l, k, j}})
                            T[at(i, p)] = t;
                    }
    });
    return Expr::enclose_nonzero(third_->T, variables(x, u));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
