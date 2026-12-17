// lift - a nonlinear reset of some states as a reset of more states
//
// The reset f of n states and m inputs becomes one of N states and M inputs: component
// state_bind[i] is f_i on the states state_bind and the inputs input_bind; every other state keeps
// its value with identity, else it becomes 0 (to be added to the resets of the other components,
// synchronize).
//
// Raises Error::not_supported if the reset changes the number of states;
// Error::wrong_value if the binds have the wrong lengths or leave N or M.
//
// Syntax:
//           lifted = reset.lift(N, M, state_bind, input_bind, identity);
//
// Inputs:
//           reset - a nonlinear reset from n to n states, with m inputs
//           N - the number of states of the result
//           M - the number of inputs of the result
//           state_bind - where the n states are among the N (0-based)
//           input_bind - where the m inputs are among the M (0-based)
//           identity - whether the other states keep their values (else 0)
//
// Outputs:
//           lifted - the reset from N to N states with M inputs
//
// See also: NonlinearReset::synchronize, LinearReset::lift, Transition::lift

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/lift.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The variables of the reset in the large space: its states, then its inputs after the N states.
std::vector<Expr> aux_values(const std::vector<int64_t> &state_bind,
                             const std::vector<int64_t> &input_bind, int64_t N) {
    std::vector<Expr> values;
    values.reserve(state_bind.size() + input_bind.size());
    for (const int64_t s : state_bind) {
        values.push_back(Expr::var(int(s)));
    }
    for (const int64_t j : input_bind) {
        values.push_back(Expr::var(int(N + j)));
    }
    return values;
}

/// The N states: each keeps its value (identity) or is 0.
std::vector<Expr> aux_rest(int64_t N, bool identity) {
    std::vector<Expr> f;
    f.reserve(std::size_t(N));
    for (int64_t i = 0; i < N; ++i) {
        f.push_back(identity ? Expr::var(int(i)) : Expr(0.0));
    }
    return f;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearReset NonlinearReset::lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                                    const std::vector<int64_t> &input_bind, bool identity) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_lift(n_, post_state_dim(), m_, N, M, state_bind, input_bind);
    }

    // 1. the reset on its states and inputs where they are in the large space
    const std::vector<Expr> bound = tensor::substitute(f_, aux_values(state_bind, input_bind, N));
    // 2. every state keeps its value or is 0
    std::vector<Expr> f = aux_rest(N, identity);
    // 3. the bound ones are f
    for (std::size_t i = 0; i < state_bind.size(); ++i) {
        f[std::size_t(state_bind[i])] = bound[i];
    }
    // 4. the reset of the large space
    return NonlinearReset(std::move(f), N, M);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
