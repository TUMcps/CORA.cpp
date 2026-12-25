// hessian_enclosure - boxes that contain the second derivatives of f and g over a box
//
// For every row of f and of g and every pair of variables (j, k) of z = (x, y, u), a range that
// contains the second derivative over the box, by interval arithmetic. The symmetric derivatives
// are derived on the first call, each pair once; an entry that is identically 0 is skipped (none).
//
// Raises Error::dimension_mismatch if a box is no column of the right dimension, and
// Error::out_of_domain unless f and g are twice differentiable on the whole box, as for
// NonlinearSys::hessian_enclosure, and Error::reach_set_explosion where a second derivative
// overflows over it.
//
// Syntax:
//           [Hf, Hg] = sys.hessian_enclosure(x, y, u);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the box of the states, bounds (n, 1)
//           y - the box of the algebraic variables, bounds (p, 1)
//           u - the box of the inputs, bounds (m, 1)
//
// Outputs:
//           Hf - n (n + p + m)^2 optional ranges of the second derivatives of f, row-major over (i,
//             j, k), each with bounds (1, 1)
//           Hg - p (n + p + m)^2 such ranges of g
//
// See also: jacobian, NonlinearSys::hessian_enclosure

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORALean: Global/ExprDiffFloatHasDerivAt.lean
// CORA.cpp: coracpp/nonlinDASys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/nonlin_das_sys/private/priv_second.h" // IWYU pragma: keep
#include "dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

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
    priv_validate_points(x.lo, y.lo, u.lo, n, p, m, 1);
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

    // 1. f and g must be twice differentiable on the whole box
    const std::vector<Range> z = variables(x, y, u);
    priv_check_twice_derivable(f_, z);
    priv_check_twice_derivable(g_, z);
    // 2. the number of variables
    const int64_t d = n_ + p_ + m_;
    // 3. the second derivatives, derived on first use: only systems that need them pay
    std::call_once(second_->once,
                   [&] { second_->H = aux_second_derivatives(jacobian_, n_ + p_, d); });
    // 4. their enclosures over the box
    const Hessians all = Expr::enclose_nonzero(second_->H, z);
    priv_check_finite(all);
    // 5. the first n rows are those of f, the rest those of g
    const auto split = all.begin() + std::ptrdiff_t(n_ * d * d);
    // 6. the Hessians of f and of g
    return {Hessians(all.begin(), split), Hessians(split, all.end())};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
