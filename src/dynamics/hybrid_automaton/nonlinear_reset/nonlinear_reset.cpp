// nonlinear_reset - the constructors of a nonlinear reset
//
// f is called once on the symbolic states x[0..n-1] and inputs u[0..m-1]; the expressions are
// kept, and a discrete-time system with f as its output equation serves the sets (evaluate). A
// reset without inputs (m = 0) gives that system one input that f does not use.
//
// Raises Error::wrong_input_in_constructor if n < 1, m < 0, q < 1, f does not return q
// expressions, or an expression uses a variable beyond x and u.
//
// Syntax:
//           NonlinearReset reset(f, n, m, q);
//           NonlinearReset reset(exprs, n, m);
//
// Inputs:
//           f - the map f(x, u), one expression per state after the jump
//           exprs - the expressions of f on the variables 0..n-1 (x) and n..n+m-1 (u)
//           n - the number of states before the jump
//           m - the number of inputs
//           q - the number of states after the jump
//
// Outputs:
//           reset - the reset x+ = f(x, u)
//
// See also: NonlinearReset::evaluate, LinearReset

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/nonlinearReset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The symbolic variables first, first + 1, ..., first + count - 1.
std::vector<Expr> aux_vars(int64_t first, int64_t count) {
    std::vector<Expr> out;
    out.reserve(std::size_t(count));
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(first + i)));
    }
    return out;
}

/// The discrete-time system whose output equation is f: the state stays, y = f(x, u).
std::shared_ptr<const NonlinearSysDT> aux_system(const std::vector<Expr> &f, int64_t n, int64_t m) {
    const int64_t m_sys = std::max<int64_t>(m, 1);
    const auto state = [](const std::vector<Expr> &x, const std::vector<Expr> &) { return x; };
    const auto output = [f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        std::vector<Expr> all = x;
        all.insert(all.end(), u.begin(), u.end());
        return tensor::substitute(f, all);
    };
    return std::make_shared<const NonlinearSysDT>(state, n, m_sys, 1.0, output, int64_t(f.size()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearReset::NonlinearReset are wrong.
void aux_check_inputs(const std::vector<Expr> &f, int64_t n, int64_t m) {
    if (!(n >= 1 && m >= 0 && !f.empty())) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "a reset needs n >= 1 states, m >= 0 inputs and at least one component, got n = " +
                std::to_string(n) + ", m = " + std::to_string(m) +
                ", components = " + std::to_string(f.size()));
    }
    for (const Expr &e : f) {
        if (!(priv_max_var(e) < n + m)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "f uses the variable " + std::to_string(priv_max_var(e)) + ", beyond the " +
                          std::to_string(n) + " states and " + std::to_string(m) + " inputs");
        }
    }
}

/// Raises if f returns another number of components than q.
void aux_check_components(int64_t components, int64_t q) {
    if (!(components == q)) {
        CORA_FAIL(Error::wrong_input_in_constructor, "f returns " + std::to_string(components) +
                                                         " components, q = " + std::to_string(q));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearReset::NonlinearReset(std::vector<Expr> f, int64_t n, int64_t m)
    : f_(std::move(f)), n_(n), m_(m) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(f_, n_, m_);
    }

    // 1. the system that evaluates the sets
    sys_ = aux_system(f_, n_, m_);
}

NonlinearReset::NonlinearReset(const InputVectorField &f, int64_t n, int64_t m, int64_t q)
    : NonlinearReset(f(aux_vars(0, std::max<int64_t>(n, 0)), aux_vars(n, std::max<int64_t>(m, 0))),
                     n, m) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_components(post_state_dim(), q);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
