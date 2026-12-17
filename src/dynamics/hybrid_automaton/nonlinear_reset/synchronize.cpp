// synchronize - the sum of nonlinear resets that jump together
//
// Resets of one shape (n to q states, m inputs), each mapping the states of one component and
// setting the others to 0 (lift without identity), add up to the reset of the joint jump; the
// states id_states, which no component maps, keep their values.
//
// Raises Error::wrong_value if there is no reset, they map different spaces, or an identity state
// is not one of the q.
//
// Syntax:
//           reset = NonlinearReset::synchronize(resets);
//           reset = NonlinearReset::synchronize(resets, id_states);
//
// Inputs:
//           resets - the resets, all from n to q states with m inputs
//           id_states - the states that keep their values (0-based); optional, default: none
//
// Outputs:
//           reset - the reset from n to q states: the sum of f, plus x_i for i in id_states
//
// See also: NonlinearReset::lift, LinearReset::synchronize, Transition::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/synchronize.m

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

/// The shapes of the resets, for the checks.
std::vector<ResetShape> aux_shapes(const std::vector<NonlinearReset> &resets) {
    std::vector<ResetShape> shapes;
    shapes.reserve(resets.size());
    for (const NonlinearReset &r : resets) {
        shapes.push_back({r.pre_state_dim(), r.post_state_dim(), r.input_dim()});
    }
    return shapes;
}

/// The q states: those of id_states keep their values, the others are 0.
std::vector<Expr> aux_identity_part(int64_t q, const std::vector<int64_t> &id_states) {
    std::vector<Expr> f(std::size_t(q), Expr(0.0));
    for (const int64_t i : id_states) {
        f[std::size_t(i)] = Expr::var(int(i));
    }
    return f;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearReset NonlinearReset::synchronize(const std::vector<NonlinearReset> &resets,
                                           const std::vector<int64_t> &id_states) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_synchronize(aux_shapes(resets), id_states);
    }

    // 1. the states that keep their values, the others 0
    std::vector<Expr> f = aux_identity_part(resets.front().post_state_dim(), id_states);
    // 2. plus every reset
    for (const NonlinearReset &r : resets) {
        for (std::size_t i = 0; i < f.size(); ++i) {
            f[i] = f[i] + r.expressions()[i];
        }
    }
    // 3. the joint reset
    return NonlinearReset(std::move(f), resets.front().pre_state_dim(), resets.front().input_dim());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
