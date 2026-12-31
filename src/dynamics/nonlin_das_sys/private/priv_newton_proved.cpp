// priv_newton_proved - whether a zero of a system is proved near a point
//
// Newton's method ends where its step is small, which proves nothing. Krawczyk's operator does:
// with R close to the inverse of the Jacobian, a box c +- r that it maps into itself holds exactly
// one zero. Its bound on the box is q_i r + |R f(c)|_i, q_i the row sums of |R J - 1| for the
// Jacobians J over the box.
//
// Syntax:
//           ok = priv_newton_test(sys, like, c, u, r, R);
//           priv_require_zero(sys, like, c, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and n components of f
//           like - a tensor of the backend
//           c - the point (n)
//           u - the input (m)
//           r - the radius of the box
//           R - the approximate inverse of the Jacobian at c, row by row (n n)
//
// Outputs:
//           ok - whether exactly one zero in the box is proved
//
// See also: steady_state, consistent_initial_state

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/steadyState.m
// CORA: contDynamics/@nonlinDASys/consistentInitialState.m
// CORALean: ContDynamics/NonlinDASys/Operations/NewtonTestTrees.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlin_das_sys/private/priv_newton_proved.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The enclosures ----------------------------------------------------------------------------------

/// The Jacobian of the states over the box x and u: the bounds of its entries, row by row.
Box aux_jacobian(const NonlinearSys &sys, const Tensor &like, const Box &x,
                 const std::optional<Box> &u) {
    const auto range = [&](const Box &b) {
        return Range(priv_column(like, b.lo), priv_column(like, b.hi));
    };
    const std::vector<Range> J =
        Expr::enclose(priv_model(sys).jacobian,
                      priv_range_variables(range(x), u ? std::optional(range(*u)) : std::nullopt));
    // the columns of the inputs are left out
    const auto n = std::size_t(sys.dim()), d = n + std::size_t(sys.input_dim());
    Box out;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out.lo.push_back(J[i * d + j].lo.item());
            out.hi.push_back(J[i * d + j].hi.item());
        }
    }
    return out;
}

/// The bounds of R M, M (n, k) given by its bounds: every sum from the last term.
Box aux_product(const Vec &R, const Box &M, std::size_t n) {
    const std::size_t k = M.lo.size() / n;
    Box out{Vec(n * k, 0.0), Vec(n * k, 0.0)};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t l = n; l-- > 0;) {
                const double a = R[i * n + l], lo = M.lo[l * k + j], hi = M.hi[l * k + j];
                out.lo[i * k + j] = lean_mul_lo(a, a, lo, hi) + out.lo[i * k + j];
                out.hi[i * k + j] = lean_mul_hi(a, a, lo, hi) + out.hi[i * k + j];
            }
        }
    }
    return out;
}

/// The box c +- r.
Box aux_about(const Vec &c, double r) {
    Box B{c, c};
    for (std::size_t i = 0; i < c.size(); ++i) {
        B.lo[i] = c[i] - r;
        B.hi[i] = c[i] + r;
    }
    return B;
}

/// The variables (x, y, u) of a differential-algebraic system from the states y and the inputs
/// (x, u), n states x.
std::vector<Expr> aux_variables(const std::vector<Expr> &y, const std::vector<Expr> &v, int64_t n) {
    std::vector<Expr> z(v.begin(), v.begin() + std::ptrdiff_t(n));
    z.insert(z.end(), y.begin(), y.end());
    z.insert(z.end(), v.begin() + std::ptrdiff_t(n), v.end());
    return z;
}


// Krawczyk's operator -----------------------------------------------------------------------------

/// The box of the one point v; none for no input.
std::optional<Box> aux_point(const Vec &v) {
    return v.empty() ? std::nullopt : std::optional<Box>(Box{v, v});
}

/// Whether the derivatives of f exist over the box.
bool aux_regular(const NonlinearSys &sys, const Tensor &like, const Box &x,
                 const std::optional<Box> &u) {
    try {
        priv_check_domain(sys, like, x, u);
    } catch (const Error &e) {
        if (e.id() == Error::out_of_domain || e.id() == Error::reach_set_explosion) {
            return false;
        }
        std::rethrow_exception(std::current_exception());
    }
    return true;
}

/// Whether the box c +- r is mapped into itself: the row sums q of |R J - 1| below 1, and q r + b
/// at most r for the magnitude b of R f(c).
bool aux_into_itself(const Box &RJ, const Vec &b, double r) {
    const std::size_t n = b.size();
    for (std::size_t i = 0; i < n; ++i) {
        Vec row(n);
        for (std::size_t j = 0; j < n; ++j) {
            const double one = i == j ? 1.0 : 0.0;
            row[j] =
                lean_maximum(std::abs(RJ.lo[i * n + j] - one), std::abs(RJ.hi[i * n + j] - one));
        }
        const double q = priv_sum_up(row);
        if (!(q < 1.0 && q * r + b[i] <= r)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The test ----------------------------------------------------------------------------------------

NonlinearSys priv_algebraic_system(const NonlinDASys &sys) {
    // 1. the rows of g, those of the stacked system after f
    const std::vector<Expr> &all = priv_dae_stacked(sys).expressions();
    const std::vector<Expr> g(all.begin() + std::ptrdiff_t(sys.dim()), all.end());
    // 2. with the inputs (x, u) and the states y
    const int64_t n = sys.dim();
    return NonlinearSys(
        [&](const std::vector<Expr> &y, const std::vector<Expr> &v) {
            return substitute(g, aux_variables(y, v, n));
        },
        sys.constraint_dim(), n + sys.input_dim());
}

std::vector<double> priv_newton_inverse(const NonlinearSys &sys, const Tensor &like,
                                        const std::vector<double> &c,
                                        const std::vector<double> &u) {
    // 1. the Jacobian at the point
    const Box J = aux_jacobian(sys, like, {c, c}, aux_point(u));
    // 2. the middle of its bounds
    Vec middle(J.lo.size());
    std::transform(J.lo.begin(), J.lo.end(), J.hi.begin(), middle.begin(),
                   [](double lo, double hi) { return 0.5 * (lo + hi); });
    // 3. its inverse, by the solver
    const Tensor M = Tensor::like(like, middle, {sys.dim(), sys.dim()});
    return M.solve(M.eye_like()).data();
}

bool priv_newton_test(const NonlinearSys &sys, const Tensor &like, const std::vector<double> &c,
                      const std::vector<double> &u, double r, const std::vector<double> &R) {
    // 1. the point, the box about it and the input
    const std::optional<Box> U = aux_point(u);
    const Box point{c, c}, B = aux_about(c, r);
    // 2. the derivatives exist there
    if (!aux_regular(sys, like, point, U) || !aux_regular(sys, like, B, U)) {
        return false;
    }
    // 3. the magnitude of R f(c)
    const Vec b = priv_norm_mag(aux_product(R, priv_enclosure(sys, like, point, U), c.size()));
    // 4. R J over the box
    const Box RJ = aux_product(R, aux_jacobian(sys, like, B, U), c.size());
    // 5. Krawczyk's operator
    return aux_into_itself(RJ, b, r);
}


// The points that are returned --------------------------------------------------------------------

double priv_newton_radius(const std::vector<double> &z) {
    // 1. the largest entry, at least one
    double scale = 1.0;
    // 2. over the entries
    for (const double v : z) {
        scale = std::max(scale, std::abs(v));
    }
    // 3. the tolerance of points at that size
    return sets::kPointsProved * scale;
}

void priv_require_zero(const NonlinearSys &sys, const Tensor &like, const std::vector<double> &c,
                       const std::vector<double> &u) {
    // 1. only while results are checked, and a point with variables
    if (!linprog_checked() || c.empty()) {
        return;
    }
    // 2. the test at the radius
    if (!priv_newton_test(sys, like, c, u, priv_newton_radius(c),
                          priv_newton_inverse(sys, like, c, u))) {
        CORA_FAIL(Error::not_converged, "no solution is proved near the point that Newton's method "
                                        "ends at (the Jacobian may be singular there)");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
