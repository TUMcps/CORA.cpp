// synchronize - the sum of linear resets that jump together
//
// Resets of one shape (n to q states, m inputs), each mapping the states of one component and
// setting the others to 0 (lift without identity), add up to the reset of the joint jump: the sums
// of A, B and c, plus the identity on the states id_states, which no component maps. A missing B
// or c counts as zero.
//
// Raises Error::wrong_value if there is no reset, they map different spaces, or an identity state
// is not one of the q.
//
// Syntax:
//           reset = LinearReset::synchronize(resets);
//           reset = LinearReset::synchronize(resets, id_states);
//
// Inputs:
//           resets - the resets, all from n to q states with m inputs
//           id_states - the states that keep their values (0-based); optional, default: none
//
// Outputs:
//           reset - the reset from n to q states
//
// See also: LinearReset::lift, NonlinearReset::synchronize, Transition::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/synchronize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shapes of the resets, for the checks.
std::vector<ResetShape> aux_shapes(const std::vector<LinearReset> &resets) {
    std::vector<ResetShape> shapes;
    shapes.reserve(resets.size());
    for (const LinearReset &r : resets) {
        shapes.push_back({r.pre_state_dim(), r.post_state_dim(), r.input_dim()});
    }
    return shapes;
}

/// The diagonal matrix (q, q) with 1 at the identity states, like A.
Tensor aux_identity_part(const Tensor &A, int64_t q, const std::vector<int64_t> &id_states) {
    std::vector<double> id(std::size_t(q), 0.0);
    for (const int64_t i : id_states) {
        id[std::size_t(i)] = 1.0;
    }
    return Tensor::like(A, id, {q, 1}).diag();
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearReset LinearReset::synchronize(const std::vector<LinearReset> &resets,
                                     const std::vector<int64_t> &id_states) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_synchronize(aux_shapes(resets), id_states);
    }

    // 1. the sums, starting from zero
    const int64_t q = resets.front().post_state_dim(), m = resets.front().input_dim();
    Tensor A = resets.front().A().zeros_like(), B = A.zeros_like({q, m}), c = A.zeros_like({q});
    // 2. the matrices of all resets added, nested to the right: r_0 + (r_1 + ... + r_k)
    for (const LinearReset &r : std::views::reverse(resets)) {
        A = r.A() + A;
        B = r.B() ? *r.B() + B : B;
        c = r.c() ? *r.c() + c : c;
    }
    // 3. the identity on the states that no component maps
    A = id_states.empty() ? A : A + aux_identity_part(A, q, id_states);
    // 4. the joint reset, without B if it has no inputs
    return LinearReset(A, m > 0 ? std::optional(B) : std::nullopt, c);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
