// parallel_hybrid_automaton - the constructor of a parallel hybrid automaton
//
//           x = (x_1, ..., x_k),   x_i' = f_i,l_i(x_i, u_i) in (l_1, ..., l_k),   u_i bound
//
// The states of component i follow those of component i - 1. Every input of a component (the most
// inputs of its locations) has one bind: a global input, or an output of another component.
//
// Raises Error::wrong_input_in_constructor if there is no component, the binds are not one list
// per component with one bind per input, or a bind names a missing component, itself, or a
// negative index.
//
// Syntax:
//           ParallelHybridAutomaton PHA(name, components, input_binds);
//
// Inputs:
//           name - the name of the automaton, any string
//           components - the hybrid automata
//           input_binds - per component, the bind of each of its inputs (InputBind)
//
// Outputs:
//           PHA - the parallel hybrid automaton
//
// See also: parallel_hybrid_automaton.h, InputBind

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of inputs of a component: the most inputs of its locations.
int64_t aux_inputs(const HybridAutomaton &HA) {
    int64_t m = 0;
    for (const Location &loc : HA.locations()) {
        m = std::max(m, loc.input_dim());
    }
    return m;
}

/// The states of each component in the joint state: consecutive blocks.
std::vector<std::vector<int64_t>> aux_state_binds(const std::vector<HybridAutomaton> &components) {
    std::vector<std::vector<int64_t>> out;
    int64_t next = 0;
    for (const HybridAutomaton &HA : components) {
        std::vector<int64_t> block;
        block.reserve(HA.dim());
        for (int64_t j = 0; j < HA.dim(); ++j) {
            block.push_back(next++);
        }
        out.push_back(std::move(block));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ParallelHybridAutomaton::ParallelHybridAutomaton are wrong.
void aux_check_inputs(const std::vector<HybridAutomaton> &components,
                      const std::vector<std::vector<InputBind>> &binds) {
    if (!(!components.empty() && binds.size() == components.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "a parallel hybrid automaton needs components and one list of input binds per "
                  "component, got " +
                      std::to_string(components.size()) + " and " + std::to_string(binds.size()));
    }
    for (std::size_t i = 0; i < components.size(); ++i) {
        // one bind per input, each a global input or another component
        if (!(int64_t(binds[i].size()) == aux_inputs(components[i]))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "component " + std::to_string(i) + " has " +
                          std::to_string(aux_inputs(components[i])) + " inputs, but " +
                          std::to_string(binds[i].size()) + " binds");
        }
        for (const InputBind &b : binds[i]) {
            const bool ok =
                b.index >= 0 && (b.is_global() || (std::size_t(b.component) < components.size() &&
                                                   std::size_t(b.component) != i));
            if (!ok) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "component " + std::to_string(i) + " binds the output " +
                              std::to_string(b.index) + " of component " +
                              std::to_string(b.component));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ParallelHybridAutomaton::ParallelHybridAutomaton(std::string name,
                                                 std::vector<HybridAutomaton> components,
                                                 std::vector<std::vector<InputBind>> input_binds)
    : name_(std::move(name)), components_(std::move(components)),
      input_binds_(std::move(input_binds)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(components_, input_binds_);
    }

    // 1. the states of the components, one block after the other
    state_binds_ = aux_state_binds(components_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
