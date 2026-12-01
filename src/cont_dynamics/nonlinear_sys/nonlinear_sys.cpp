// nonlinear_sys - the constructors of NonlinearSys
//
// The constructor calls the dynamics on symbolic states and inputs, z = (x, u), and
// differentiates the result twice; the third derivatives are derived on their first use. The
// evaluators run those expressions on tensors, or over boxes, all entries of a derivative in one
// pass that shares their common subexpressions.
//
// See also: cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h, reach.cpp

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/nonlinearSys.m
// CORA: contDynamics/@contDynamics/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::NonlinearSys are wrong.
void aux_check_inputs(int64_t n, int64_t m, int64_t r) {
    if (!(n >= 1 && m >= 0 && r >= 1))
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "NonlinearSys: needs at least one state, m >= 0 inputs and one component, got n = " +
                std::to_string(n) + ", m = " + std::to_string(m) + ", r = " + std::to_string(r));
}

/// Raises if the inputs of NonlinearSys::NonlinearSys are wrong.
void aux_check_late(const std::vector<Expr> &f_, int64_t r, int64_t n) {
    if (!(static_cast<int64_t>(f_.size()) == r))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NonlinearSys: the dynamics returned " + std::to_string(f_.size()) +
                      " components for a system of dimension " + std::to_string(n) +
                      (r == n ? "" : " with " + std::to_string(r) + " components"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// f(x) is f(x, u) without inputs.
NonlinearSys::NonlinearSys(const Dynamics &f, int64_t n)
    : NonlinearSys([&f](const std::vector<Expr> &x, const std::vector<Expr> &) { return f(x); }, n,
                   0) {}

NonlinearSys::NonlinearSys(const InputDynamics &f, int64_t n, int64_t m)
    : NonlinearSys(f, n, m, n) {}

NonlinearSys::NonlinearSys(const InputDynamics &f, int64_t n, int64_t m, int64_t r)
    : n_(n), m_(m), r_(r), third_(std::make_shared<ThirdOrder>()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(n, m, r);

    // the symbolic states and inputs, and f on them
    std::vector<Expr> x, u;
    for (int64_t i = 0; i < n; ++i) x.push_back(Expr::var(int(i)));
    for (int64_t i = 0; i < m; ++i) u.push_back(Expr::var(int(n + i)));
    f_ = f(x, u);

    if (checks.on()) aux_check_late(f_, r, n);

    // Row-major over z = (x, u): the Jacobian (i, j) and its symmetric Hessian (i, j, k).
    const int64_t d = n + m;
    hessian_.assign(std::size_t(r * d * d), Expr(0.0));
    for (int64_t i = 0; i < r; ++i)
        for (int64_t j = 0; j < d; ++j) {
            jacobian_.push_back(f_[std::size_t(i)].diff(int(j)));
            for (int64_t k = j; k < d; ++k) {
                const Expr h = jacobian_.back().diff(int(k));
                hessian_[std::size_t((i * d + j) * d + k)] = h;
                hessian_[std::size_t((i * d + k) * d + j)] = h;
            }
        }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
