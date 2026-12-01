// nonlin_das_sys - the constructors of NonlinDASys
//
// The constructor calls f and g on symbolic states, algebraic variables and inputs, z = (x, y, u),
// and differentiates the result once; the second derivatives are derived on their first use,
// because a decomposition evaluates them on its subsystems only. The evaluators run those
// expressions on tensors, or over boxes, all entries of a derivative in one pass.
//
// See also: cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/nonlinDASys.m
// CORA: contDynamics/@contDynamics/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"

#include <mutex>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::NonlinDASys are wrong.
void aux_check_inputs(int64_t n, int64_t m, int64_t p) {
    if (!(n >= 1 && m >= 0 && p >= 1))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NonlinDASys: needs at least one state and one algebraic variable and m >= 0 "
                  "inputs, got n = " +
                      std::to_string(n) + ", m = " + std::to_string(m) +
                      ", p = " + std::to_string(p));
}

/// Raises if the inputs of NonlinDASys::NonlinDASys are wrong.
void aux_check_late(const std::vector<Expr> &f_, int64_t n, const std::vector<Expr> &g_,
                    int64_t p) {
    if (!(static_cast<int64_t>(f_.size()) == n && static_cast<int64_t>(g_.size()) == p))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NonlinDASys: f returned " + std::to_string(f_.size()) + " components for " +
                      std::to_string(n) + " states and g " + std::to_string(g_.size()) + " for " +
                      std::to_string(p) + " constraints");
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinDASys::NonlinDASys(const DaeDynamics &f, const DaeDynamics &g, int64_t n, int64_t m,
                         int64_t p)
    : n_(n), m_(m), p_(p), second_(std::make_shared<Second>()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(n, m, p);

    // the symbolic states, algebraic variables and inputs, and f and g on them
    std::vector<Expr> x, y, u;
    for (int64_t i = 0; i < n; ++i) x.push_back(Expr::var(int(i)));
    for (int64_t i = 0; i < p; ++i) y.push_back(Expr::var(int(n + i)));
    for (int64_t i = 0; i < m; ++i) u.push_back(Expr::var(int(n + p + i)));
    f_ = f(x, y, u);
    g_ = g(x, y, u);

    if (checks.on()) aux_check_late(f_, n, g_, p);

    // the Jacobian of (f, g) over z, row-major
    const int64_t d = n + p + m;
    for (const std::vector<Expr> *rows : {&f_, &g_})
        for (const Expr &row : *rows)
            for (int64_t j = 0; j < d; ++j) jacobian_.push_back(row.diff(int(j)));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
