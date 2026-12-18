// resolve - a nonlinear reset of the joint state with the inputs of the components bound
//
// The lifted reset of a parallel hybrid automaton has one input per local input of a component
// (the slots, component after component). A slot bound to a global input becomes that input; one
// bound to output l of component k becomes outputs[k][l], an expression of the joint state. The
// result has the G global inputs (the largest global index bound plus one); slots bound to the
// same global input become the same input.
//
// Raises Error::dimension_mismatch if the reset has not one input per slot; Error::wrong_value if
// a bind names a missing output or an output uses an input.
//
// Syntax:
//           resolved = reset.resolve(outputs, input_binds);
//
// Inputs:
//           reset - a nonlinear reset of N states with one input per slot
//           outputs - outputs[k] the outputs of component k on the joint state (variables 0..N-1)
//           input_binds - input_binds[i] the binds of the inputs of component i
//
// Outputs:
//           resolved - the reset of N states with the G global inputs
//
// See also: LinearReset::resolve, ParallelHybridAutomaton::merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/resolve.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The expression of a slot: the global input (after the N states), or the bound output.
Expr aux_slot(const InputBind &b, int64_t N, const std::vector<std::vector<Expr>> &outputs) {
    if (b.is_global()) {
        return Expr::var(int(N + b.index));
    }
    return outputs[std::size_t(b.component)][std::size_t(b.index)];
}

/// The number of outputs of each component.
std::vector<int64_t> aux_counts(const std::vector<std::vector<Expr>> &outputs) {
    std::vector<int64_t> counts;
    counts.reserve(outputs.size());
    for (const auto &out : outputs) {
        counts.push_back(int64_t(out.size()));
    }
    return counts;
}

/// The variables of the reset: its n states stay, each slot becomes its global input or the
/// output it is bound to.
std::vector<Expr> aux_values(int64_t n, const std::vector<std::vector<InputBind>> &input_binds,
                             const std::vector<std::vector<Expr>> &outputs) {
    std::vector<Expr> values;
    values.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        values.push_back(Expr::var(int(i)));
    }
    for (const auto &binds : input_binds) {
        for (const InputBind &b : binds) {
            values.push_back(aux_slot(b, n, outputs));
        }
    }
    return values;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the outputs are not expressions of the N states alone.
void aux_check_outputs(const std::vector<std::vector<Expr>> &outputs, int64_t N) {
    for (const auto &out : outputs) {
        for (const Expr &e : out) {
            if (!(priv_max_var(e) < N)) {
                CORA_FAIL(Error::wrong_value,
                          std::string("an output bound to an input may use the states only"));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearReset
NonlinearReset::resolve(const std::vector<std::vector<Expr>> &outputs,
                        const std::vector<std::vector<InputBind>> &input_binds) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_resolve(m_, aux_counts(outputs), input_binds);
        aux_check_outputs(outputs, n_);
    }

    // 1. the states stay, each slot becomes its global input or the output it is bound to
    const std::vector<Expr> values = aux_values(n_, input_binds, outputs);
    // 2. the reset with the global inputs
    return NonlinearReset(tensor::substitute(f_, values), n_, priv_global_inputs(input_binds));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
