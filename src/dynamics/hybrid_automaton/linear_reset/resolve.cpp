// resolve - a linear reset of the joint state with the inputs of the components bound
//
// The lifted reset of a parallel hybrid automaton has one input per local input of a component
// (the slots, component after component). A slot bound to output l of component k feeds that
// output, row l of outputs[k] on the joint state, through its column of B into A; a slot bound to
// global input g adds its column of B to column g of the new B. The result has the G global inputs
// (the largest global index bound plus one; no B if G = 0). The outputs of the linear systems are
// y = C x, without a feedthrough or an offset.
//
// Raises Error::dimension_mismatch if the reset has not one input per slot or an output has not
// the joint states as columns; Error::wrong_value if a bind names a missing output.
//
// Syntax:
//           resolved = reset.resolve(outputs, input_binds);
//
// Inputs:
//           reset - a linear reset of N states with one input per slot
//           outputs - outputs[k] the output matrix of component k on the joint state (p_k, N)
//           input_binds - input_binds[i] the binds of the inputs of component i
//
// Outputs:
//           resolved - the reset of N states with the G global inputs
//
// See also: NonlinearReset::resolve, ParallelHybridAutomaton::merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/resolve.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if an output matrix has not the N joint states as columns.
void aux_check_outputs(const std::vector<Tensor> &outputs, int64_t N) {
    for (const Tensor &C : outputs) {
        if (!(C.ndim() == 2 && C.shape()[1] == N)) {
            CORA_FAIL(Error::dimension_mismatch, "every output matrix needs the " +
                                                     std::to_string(N) +
                                                     " joint states as columns");
        }
    }
}


// Resolving ---------------------------------------------------------------------------------------

/// The number of outputs of each component.
std::vector<int64_t> aux_counts(const std::vector<Tensor> &outputs) {
    std::vector<int64_t> counts;
    counts.reserve(outputs.size());
    for (const Tensor &C : outputs) {
        counts.push_back(C.ndim() == 2 ? C.shape()[0] : 0);
    }
    return counts;
}

/// The part of one slot: into A through the output it is bound to, or into its global input.
void aux_add_slot(Tensor &A, Tensor &Bg, const Tensor &column, const InputBind &b,
                  const std::vector<Tensor> &outputs, int64_t G) {
    if (b.is_global()) {
        std::vector<double> unit(std::size_t(G), 0.0);
        unit[std::size_t(b.index)] = 1.0;
        Bg = column.matmul(Tensor::like(column, unit, {1, G})) + Bg;
        return;
    }
    A = column.matmul(outputs[std::size_t(b.component)].slice(0, b.index, b.index + 1)) + A;
}

/// The sums of the parts of all slots, nested to the right over the slots of a component and
/// then over the components. A and Bg are zero on entry; the slots are the columns of B.
void aux_sum_slots(Tensor &A, Tensor &Bg, const std::optional<Tensor> &B,
                   const std::vector<std::vector<InputBind>> &input_binds,
                   const std::vector<Tensor> &outputs, int64_t G) {
    int64_t slot = 0;
    for (const auto &binds : input_binds) {
        slot += int64_t(binds.size());
    }
    for (const std::vector<InputBind> &binds : std::views::reverse(input_binds)) {
        Tensor A_part = A.zeros_like(), B_part = Bg.zeros_like();
        for (const InputBind &b : std::views::reverse(binds)) {
            --slot;
            aux_add_slot(A_part, B_part, B->slice(1, slot, slot + 1), b, outputs, G);
        }
        A = A_part + A;
        Bg = B_part + Bg;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearReset LinearReset::resolve(const std::vector<Tensor> &outputs,
                                 const std::vector<std::vector<InputBind>> &input_binds) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_resolve(input_dim(), aux_counts(outputs), input_binds);
        aux_check_outputs(outputs, pre_state_dim());
    }

    // 1. the global inputs and the matrices to add to
    const int64_t G = priv_global_inputs(input_binds);
    Tensor A = A_.zeros_like(), Bg = A_.zeros_like({post_state_dim(), G});
    // 2. the parts of all slots, into A through the outputs and into the global inputs
    aux_sum_slots(A, Bg, B_, input_binds, outputs, G);
    A = A_ + A;
    // 3. the reset with the global inputs, without B if there are none
    return LinearReset(A, G > 0 ? std::optional(Bg) : std::nullopt, c_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
