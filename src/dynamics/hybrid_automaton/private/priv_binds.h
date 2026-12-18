// priv_binds - the checks and the bookkeeping of the binds of lifted and synchronized resets
//
// lift, synchronize and resolve of linear and nonlinear resets share their checks and the numbering
// of the inputs: the local inputs of the components are numbered one after the other (the slots of
// component i start at offsets[i]), and the global inputs are 0, ..., G - 1.
//
// Syntax:
//           priv_check_lift(n, q, m, N, M, state_bind, input_bind);
//           priv_check_synchronize(shapes, id_states);
//           offsets = priv_slot_offsets(input_binds);
//           G = priv_global_inputs(input_binds);
//
// See also: LinearReset::lift, NonlinearReset::resolve, ParallelHybridAutomaton

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the bind helpers of the resets.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/global/expr.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The spaces a reset maps: n states before, q after, m inputs.
struct ResetShape {
    int64_t pre;    ///< the states before the jump
    int64_t post;   ///< the states after the jump
    int64_t inputs; ///< the inputs
};

/// Raises if a reset from n to q states with m inputs cannot be lifted by the binds into N and M.
void priv_check_lift(int64_t n, int64_t q, int64_t m, int64_t N, int64_t M,
                     const std::vector<int64_t> &state_bind,
                     const std::vector<int64_t> &input_bind);

/// Raises if the resets do not map one space each or an identity state is not one of theirs.
void priv_check_synchronize(const std::vector<ResetShape> &shapes,
                            const std::vector<int64_t> &id_states);

/// The first local input (slot) of each component; one more entry, the number of slots.
std::vector<int64_t> priv_slot_offsets(const std::vector<std::vector<InputBind>> &input_binds);

/// The number of global inputs: the largest global index bound plus one.
int64_t priv_global_inputs(const std::vector<std::vector<InputBind>> &input_binds);

/// Raises if a reset of N states with M inputs cannot be resolved by the binds and the outputs
/// (one entry per component, `outputs` the number of outputs of each).
void priv_check_resolve(int64_t M, const std::vector<int64_t> &outputs,
                        const std::vector<std::vector<InputBind>> &input_binds);

/// The largest variable an expression uses, -1 if it uses none.
int priv_max_var(const tensor::Expr &e);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
