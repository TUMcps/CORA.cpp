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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_second.h" // IWYU pragma: keep
#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The symbolic second derivatives of the rows of f then g by the variables z = (x, y, u), each
/// pair of variables derived once: row-major (i, j, k).
std::vector<Expr> aux_second_derivatives(const std::vector<Expr> &jacobian, int64_t rows,
                                         int64_t d) {
    std::vector<Expr> H(std::size_t(rows * d * d), Expr(0.0));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            const Expr &first = jacobian[std::size_t(i * d + j)];
            for (int64_t k = j; k < d; ++k) {
                const Expr h = first.diff(int(k));
                H[std::size_t((i * d + j) * d + k)] = h;
                H[std::size_t((i * d + k) * d + j)] = h;
            }
        }
    }
    return H;
}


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
    if (checks.on()) {
        aux_check_inputs(x, y, u, n_, p_, m_);
    }

    // 1. the number of variables
    const int64_t d = n_ + p_ + m_;
    // 2. the second derivatives, derived on first use: only the systems whose remainder is
    // evaluated pay for them
    std::call_once(second_->once,
                   [&] { second_->H = aux_second_derivatives(jacobian_, n_ + p_, d); });
    // 3. their enclosures over the box
    const Hessians all = Expr::enclose_nonzero(second_->H, variables(x, y, u));
    // 4. the first n rows are those of f, the rest those of g
    const auto split = all.begin() + std::ptrdiff_t(n_ * d * d);
    // 5. the Hessians of f and of g
    return {Hessians(all.begin(), split), Hessians(split, all.end())};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
