// hessian_enclosure - the hessian_enclosure of NonlinDASys
//
// Syntax:
//           res = N.hessian_enclosure(x, y, u);
//
// Inputs:
//           x - a Range
//           y - a Range
//           u - a Range
//
// Outputs:
//           res - the Hessians of f and of g (a pair)
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_is_matrix.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::hessian_enclosure are wrong.
void aux_check_inputs(const Range &x, const Range &y, const Range &u, int64_t n, int64_t p,
                      int64_t m) {
    priv_validate_points("hessian_enclosure", x.lo, y.lo, u.lo, n, p, m, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The symmetric second derivatives of the rows of f then g, each pair of variables derived once.
std::pair<Hessians, Hessians> NonlinDASys::hessian_enclosure(const Range &x, const Range &y,
                                                             const Range &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(x, y, u, n_, p_, m_);

    const int64_t d = n_ + p_ + m_, rows = n_ + p_;
    // derived on first use: only the systems whose remainder is evaluated pay for them
    std::call_once(second_->once, [&] {
        std::vector<Expr> &H = second_->H;
        H.assign(std::size_t(rows * d * d), Expr(0.0));
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < d; ++j) {
                const Expr &first = jacobian_[std::size_t(i * d + j)];
                for (int64_t k = j; k < d; ++k) {
                    const Expr h = first.diff(int(k));
                    H[std::size_t((i * d + j) * d + k)] = h;
                    H[std::size_t((i * d + k) * d + j)] = h;
                }
            }
    });
    const Hessians all = Expr::enclose_nonzero(second_->H, variables(x, y, u));
    // the first n rows are those of f, the rest those of g
    const auto split = all.begin() + std::ptrdiff_t(n_ * d * d);
    return {Hessians(all.begin(), split), Hessians(split, all.end())};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
