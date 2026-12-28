// nonlin_das_sys - the constructors of the nonlinear differential-algebraic system
//
//           x' = f(x, y, u),   0 = g(x, y, u),   z = h(x, y, u)
//
// The constructor calls f and g on symbolic states, algebraic variables and inputs, z = (x, y, u),
// and differentiates the result once; the second derivatives are derived on their first use,
// because a decomposition evaluates them on its subsystems only. The evaluators run those
// expressions on tensors, or over boxes, all entries of a derivative in one pass. Raises
// Error::wrong_input_in_constructor for n < 1, m < 0, p < 1, and when f or g returns another number
// of components than n or p.
//
// Syntax:
//           NonlinDASys sys(f, g, n, m, p);
//           NonlinDASys sys(f, g, n, m, p, h, r);
//
// Inputs:
//           f - the dynamics of the states, written on symbolic states x[0..n-1], algebraic
//             variables y[0..p-1] and inputs u[0..m-1], returning one expression per state
//           g - the constraints, written on the same variables, returning one expression per
//             algebraic variable
//           n - the number of states
//           m - the number of inputs
//           p - the number of algebraic variables, and of constraints
//           h - the output equation, written on the same variables; default: the outputs are x
//           r - the number of outputs, at least 1
//
// Outputs:
//           sys - the differential-algebraic system x' = f(x, y, u), 0 = g(x, y, u) with n states,
//             m inputs and p algebraic variables
//
// See also: nonlin_das_sys.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/nonlinDASys.m
// CORA: contDynamics/@contDynamics/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/nonlin_das_sys/private/priv_second.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The `count` symbolic variables from the index `first`.
std::vector<Expr> aux_variables(int64_t first, int64_t count) {
    std::vector<Expr> variables;
    variables.reserve(std::size_t(count));
    for (int64_t i = 0; i < count; ++i) {
        variables.push_back(Expr::var(int(first + i)));
    }
    return variables;
}
/// The Jacobian of (f, g) over the d variables, row-major.
std::vector<Expr> aux_jacobian(const std::vector<Expr> &f, const std::vector<Expr> &g, int64_t d) {
    std::vector<Expr> jacobian;
    for (const std::vector<Expr> *rows : {&f, &g}) {
        for (const Expr &row : *rows) {
            for (int64_t j = 0; j < d; ++j) {
                jacobian.push_back(row.diff(int(j)));
            }
        }
    }
    return jacobian;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::NonlinDASys are wrong.
void aux_check_inputs(int64_t n, int64_t m, int64_t p) {
    if (!(n >= 1 && m >= 0 && p >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "needs at least one state and one algebraic variable and m >= 0 "
                  "inputs, got n = " +
                      std::to_string(n) + ", m = " + std::to_string(m) +
                      ", p = " + std::to_string(p));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinDASys::NonlinDASys(const DaeDynamics &f, const DaeDynamics &g, int64_t n, int64_t m,
                         int64_t p)
    : ContDynamics("NonlinDASys"), n_(n), m_(m), p_(p), second_(std::make_shared<Second>()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, m, p);
    }

    // 1. the symbolic states
    const std::vector<Expr> x = aux_variables(0, n);
    // 2. the symbolic algebraic variables
    const std::vector<Expr> y = aux_variables(n, p);
    // 3. the symbolic inputs
    const std::vector<Expr> u = aux_variables(n + p, m);
    // 4. f on them
    f_ = f(x, y, u);
    // 5. g on them
    g_ = g(x, y, u);
    // 6. f and g give a component per state and per constraint
    if (!(static_cast<int64_t>(f_.size()) == n && static_cast<int64_t>(g_.size()) == p)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "f returned " + std::to_string(f_.size()) + " components for " +
                      std::to_string(n) + " states and g " + std::to_string(g_.size()) + " for " +
                      std::to_string(p) + " constraints");
    }
    // 7. the Jacobian of (f, g) over z, row-major
    jacobian_ = aux_jacobian(f_, g_, n + p + m);
}

NonlinDASys::NonlinDASys(const DaeDynamics &f, const DaeDynamics &g, int64_t n, int64_t m,
                         int64_t p, const DaeDynamics &h, int64_t r)
    : NonlinDASys(f, g, n, m, p) {
    // 1. h with (x, y) as its states
    const auto equation = [&h, n](const std::vector<Expr> &z, const std::vector<Expr> &u) {
        const auto split = z.begin() + n;
        return h(std::vector<Expr>(z.begin(), split), std::vector<Expr>(split, z.end()), u);
    };
    // 2. its derivatives
    output_ = std::make_shared<const NonlinearSys>(equation, n + p, m, r);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
