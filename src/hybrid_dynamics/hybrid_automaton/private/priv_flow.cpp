// priv_flow - the flow of a location over a time and the membership of a point in a region
//
// The flow of a linear location x' = A x + B u + c under a constant input is exact: the state
// after the time tau is the upper block of exp([A, B u + c; 0, 0] tau) [x; 1]. A nonlinear flow
// takes one Runge-Kutta-4 step of length tau. A region (an invariant or a guard) holds a point if
// every inequality holds up to tol relative to its bound, and every equality up to tol.
//
// Syntax:
//           Tensor x1 = priv_flow_step(loc, x, u, tau);
//           bool in = priv_region_contains(region, x, tol, "simulate");
//
// See also: hybrid_automaton/simulate.cpp

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps behind CORA's simulate of a location (ode45 there).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/region.h"
#include "hybrid_dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exact step of a linear flow: the exponential of the augmented matrix, with the affine part
/// B u + c as a last column.
Tensor aux_linear_step(const LinearSys &sys, const Tensor &c, const Tensor &x,
                       const std::optional<Tensor> &u, double tau) {
    const int64_t n = sys.dim();
    Tensor affine = c;
    if (sys.B() && u) {
        affine = affine + sys.B()->matmul(u->reshape(Shape{u->shape()[0], 1})).squeeze(-1);
    }
    const Tensor top = Tensor::concat({sys.A(), affine.reshape(Shape{n, 1})}, 1);
    const Tensor M = Tensor::concat({top, top.zeros_like(Shape{1, n + 1})}, 0) * tau;
    const Tensor E = M.expm();
    return E.slice(0, 0, n).slice(1, 0, n).matmul(x.reshape(Shape{n, 1})).squeeze(-1) +
           E.slice(0, 0, n).slice(1, n, n + 1).squeeze(-1);
}

/// One step of the classical Runge-Kutta method.
Tensor aux_runge_kutta(const NonlinearSys &sys, const Tensor &x, const std::optional<Tensor> &u,
                       double tau) {
    const auto f = [&](const Tensor &z) { return sys.dynamics(z, u); };
    const Tensor k1 = f(x), k2 = f(x + k1 * (tau / 2)), k3 = f(x + k2 * (tau / 2));
    const Tensor k4 = f(x + k3 * tau);
    return x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (tau / 6);
}

/// Whether the rows A p <= b (an equality: A p = b) hold at the point p, up to the relative
/// tolerance tol; no rows hold trivially.
bool aux_rows_hold(const Tensor &A, const Tensor &b, const std::vector<double> &p, double tol,
                   bool equality) {
    if (!A.defined() || A.ndim() != 2 || A.shape()[0] == 0) {
        return true;
    }
    const std::vector<double> a = A.data(), c = b.data();
    const int64_t rows = A.shape()[0], n = A.shape()[1];
    for (int64_t r = 0; r < rows; ++r) {
        double v = -c[std::size_t(r)];
        for (int64_t j = 0; j < n; ++j) {
            v += a[std::size_t(r * n + j)] * p[std::size_t(j)];
        }
        const double bound = tol * std::max(1.0, std::abs(c[std::size_t(r)]));
        if (v > bound || (equality && v < -bound)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The state after the time tau from x with the constant input u: the exact step of a linear flow,
/// one Runge-Kutta step of a nonlinear one.
Tensor priv_flow_step(const Location &loc, const Tensor &x, const std::optional<Tensor> &u,
                      double tau) {
    // 1. a linear flow: the exponential of the augmented matrix
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        return aux_linear_step(*sys, loc.c(), x, u, tau);
    }
    // 2. a nonlinear flow: one step of the classical Runge-Kutta method
    if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
        return aux_runge_kutta(*sys, x, u, tau);
    }
    // 3. a location of a linear parametric system has no single flow
    CORA_FAIL(Error::not_supported,
              "simulate: a location of a linear parametric system has no single flow");
}


// The Regions -------------------------------------------------------------------------------------

/// Whether the point x lies in the invariant or guard R, up to the relative tolerance tol; a level
/// set region is refused with Error::not_supported, naming `op`.
bool priv_region_contains(const Region &R, const Tensor &x, double tol, const char *op) {
    // 1. refused for a level set region
    if (region_level_set(R)) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": a level set invariant or guard is not supported");
    }
    // 2. the inequalities and the equalities of the polytope
    const Polytope::Constraints C = std::get<Polytope>(R).constraints();
    // 3. the point on the host
    const std::vector<double> p = x.data();
    // 4. every inequality holds and every equality
    return aux_rows_hold(C.A, C.b, p, tol, false) && aux_rows_hold(C.Ae, C.be, p, tol, true);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
