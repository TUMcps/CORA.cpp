// nonlinear_sys - the constructors of the nonlinear system
//
//           x' = f(x, u)
//
// The constructor calls f on symbolic states and inputs, z = (x, u), and differentiates the result
// twice; the third derivatives are derived on their first use. The evaluators run those expressions
// on tensors, or over boxes, all entries of a derivative in one pass that shares their common
// subexpressions. Raises Error::wrong_input_in_constructor for n < 1, m < 0, r < 1, and when f
// returns another number of components than r.
//
// Syntax:
//           NonlinearSys sys(f, n);
//           NonlinearSys sys(f, n, m);
//           NonlinearSys sys(f, n, m, r);
//
// Inputs:
//           f - the dynamics, written on symbolic states x[0..n-1] and inputs u[0..m-1]: f(x), or
//             f(x, u) returning one expression per component
//           n - the number of states
//           m - the number of inputs
//           r - the number of components of f, if not n (the output equation y = f(x, u) of a
//             discrete-time system)
//
// Outputs:
//           sys - the nonlinear system x' = f(x, u) with n states, m inputs and r components of f
//
// See also: nonlinear_sys.h, reach.cpp

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/nonlinearSys.m
// CORA: contDynamics/@contDynamics/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_third_order.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The dynamics f on the symbolic states and inputs; one component per output, as CORA.
std::vector<Expr> aux_dynamics(const InputVectorField &f, int64_t n, int64_t m, int64_t r) {
    std::vector<Expr> x, u;
    for (int64_t i = 0; i < n; ++i) {
        x.push_back(Expr::var(int(i)));
    }
    for (int64_t i = 0; i < m; ++i) {
        u.push_back(Expr::var(int(n + i)));
    }
    std::vector<Expr> out = f(x, u);
    // not an input check: the number of components follows from evaluating f
    if (!(static_cast<int64_t>(out.size()) == r)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the dynamics returned " + std::to_string(out.size()) +
                      " components for a system of dimension " + std::to_string(n) +
                      (r == n ? "" : " with " + std::to_string(r) + " components"));
    }
    return out;
}

/// The Jacobian (i, j) and its symmetric Hessian (i, j, k) of f, row-major over z = (x, u).
std::pair<std::vector<Expr>, std::vector<Expr>> aux_derivatives(const std::vector<Expr> &f,
                                                                int64_t r, int64_t d) {
    std::vector<Expr> jacobian, hessian(std::size_t(r * d * d), Expr(0.0));
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            jacobian.push_back(f[std::size_t(i)].diff(int(j)));
            for (int64_t k = j; k < d; ++k) {
                const Expr h = jacobian.back().diff(int(k));
                hessian[std::size_t((i * d + j) * d + k)] = h;
                hessian[std::size_t((i * d + k) * d + j)] = h;
            }
        }
    }
    return {jacobian, hessian};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::NonlinearSys are wrong.
void aux_check_inputs(int64_t n, int64_t m, int64_t r) {
    if (!(n >= 1 && m >= 0 && r >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "needs at least one state, m >= 0 inputs and one component, got n = " +
                      std::to_string(n) + ", m = " + std::to_string(m) +
                      ", r = " + std::to_string(r));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// f(x) is f(x, u) without inputs.
NonlinearSys::NonlinearSys(const VectorField &f, int64_t n)
    : NonlinearSys([&f](const std::vector<Expr> &x, const std::vector<Expr> &) { return f(x); }, n,
                   0) {}

NonlinearSys::NonlinearSys(const InputVectorField &f, int64_t n, int64_t m)
    : NonlinearSys(f, n, m, n) {}

NonlinearSys::NonlinearSys(const InputVectorField &f, int64_t n, int64_t m, int64_t r)
    : ContDynamics("NonlinearSys"), n_(n), m_(m), r_(r), third_(std::make_shared<ThirdOrder>()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, m, r);
    }

    // 1. f on the symbolic states and inputs
    f_ = aux_dynamics(f, n, m, r);
    // 2. its Jacobian and Hessian
    std::tie(jacobian_, hessian_) = aux_derivatives(f_, r, n + m);
    // 3. the trees of the steps of reach, with the operations that have a domain
    model_ = priv_make_model(f_, jacobian_, hessian_, r, n + m);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
