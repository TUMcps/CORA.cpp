// merge_transition_sets - the transitions of the joint state of a parallel hybrid automaton
//
// A transition without label jumps alone: lifted to the joint state, the other states keep their
// values, and only its component changes its location. The transitions of one label jump
// together, one of every component that knows the label (each combination if a component has
// several): the guards intersected, the resets added with the identity on the states of the other
// components (Transition::synchronize), every participant to its target. The inputs of every reset
// are then resolved (global inputs, or the outputs of the components it reads). The targets are
// location indices.
//
// Raises Error::wrong_value for a location tuple that names no location of each component, or a
// reset with more inputs than its component has binds.
//
// Syntax:
//           trans = PHA.merge_transition_sets(locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states
//           locations - a location tuple
//
// Outputs:
//           trans - the transitions of the joint state, targets location indices
//
// See also: ParallelHybridAutomaton::location_product, Transition::lift, Transition::synchronize

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_instantTransition.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Joint transitions -------------------------------------------------------------------------------

/// What the transitions of one location tuple share: the spaces, the slots and the outputs.
struct Context {
    const ParallelHybridAutomaton &PHA;
    const std::vector<int64_t> &locations;
    int64_t N, M;
    std::vector<int64_t> offsets;
    std::vector<Tensor> outputs;
    std::vector<std::vector<tensor::Expr>> exprs;
};

/// A transition of component i lifted to the joint state without identity: its states where they
/// are, its inputs the first slots of the component.
Transition aux_lift(const Context &ctx, std::size_t i, const Transition &t) {
    const int64_t m = reset_input_dim(t.reset());
    const int64_t first = ctx.offsets[i], slots = ctx.offsets[i + 1] - first;
    if (!(m <= slots)) {
        CORA_FAIL(Error::wrong_value, "a reset of component " + std::to_string(i) + " has " +
                                          std::to_string(m) + " inputs, the component " +
                                          std::to_string(slots) + " binds");
    }
    std::vector<int64_t> input_bind(static_cast<std::size_t>(m));
    for (int64_t j = 0; j < m; ++j) {
        input_bind[std::size_t(j)] = first + j;
    }
    return t.lift(ctx.N, ctx.M, ctx.PHA.state_binds()[i], input_bind, false);
}

/// Whether the linear reset of the slots reads an output g(x, u) of a location.
bool aux_reads_output(const Context &ctx, const LinearReset &r) {
    if (!r.B()) {
        return false;
    }
    const std::vector<double> B = r.B()->data();
    int64_t slot = 0;
    for (const std::vector<InputBind> &binds : ctx.PHA.input_binds()) {
        for (const InputBind &b : binds) {
            const bool own =
                !b.is_global() && priv_has_output(ctx.PHA, ctx.locations, std::size_t(b.component));
            for (int64_t i = 0; own && i < ctx.N; ++i) {
                if (B[std::size_t(i * ctx.M + slot)] != 0.0) {
                    return true;
                }
            }
            ++slot;
        }
    }
    return false;
}

/// The joint transition of the participants (component, transition): synchronized, the states of
/// the others kept, to the tuple of the targets, its reset resolved.
Transition aux_joint(const Context &ctx,
                     const std::vector<std::pair<std::size_t, const Transition *>> &parts) {
    std::vector<Transition> lifted;
    std::vector<int64_t> target = ctx.locations;
    std::vector<bool> jumps(ctx.PHA.components().size(), false);
    for (const auto &[i, t] : parts) {
        lifted.push_back(aux_lift(ctx, i, *t));
        target[i] = t->target();
        jumps[i] = true;
    }
    // the states of the components that do not jump keep their values
    std::vector<int64_t> id_states;
    for (std::size_t i = 0; i < jumps.size(); ++i) {
        const std::vector<int64_t> &sb = ctx.PHA.state_binds()[i];
        id_states.insert(id_states.end(), jumps[i] ? sb.end() : sb.begin(), sb.end());
    }
    std::sort(id_states.begin(), id_states.end());
    const Transition joint =
        Transition::synchronize(lifted, id_states, ctx.PHA.location_index(target));
    // the inputs of the reset: global inputs or the outputs of the components
    Reset resolved = std::visit(
        [&](const auto &r) -> Reset {
            if constexpr (std::is_same_v<std::decay_t<decltype(r)>, LinearReset>) {
                if (aux_reads_output(ctx, r)) {
                    return r.nonlinear_reset().resolve(ctx.exprs, ctx.PHA.input_binds());
                }
                return r.resolve(ctx.outputs, ctx.PHA.input_binds());
            } else {
                return r.resolve(ctx.exprs, ctx.PHA.input_binds());
            }
        },
        joint.reset());
    return Transition(joint.guard(), std::move(resolved), joint.target(), joint.label());
}

/// Every combination of one transition per participating component, appended as joint ones.
void aux_combinations(const Context &ctx, const std::vector<int64_t> &components,
                      const std::vector<std::vector<const Transition *>> &parts,
                      std::vector<Transition> &out) {
    std::vector<std::size_t> pick(parts.size(), 0);
    while (true) {
        std::vector<std::pair<std::size_t, const Transition *>> combo;
        combo.reserve(parts.size());
        for (std::size_t p = 0; p < parts.size(); ++p) {
            combo.emplace_back(std::size_t(components[p]), parts[p][pick[p]]);
        }
        out.push_back(aux_joint(ctx, combo));
        // the next combination, the first part the fastest
        std::size_t p = 0;
        while (p < parts.size() && ++pick[p] == parts[p].size()) {
            pick[p++] = 0;
        }
        if (p == parts.size()) {
            return;
        }
    }
}


// Unlabeled and labeled ---------------------------------------------------------------------------

/// The transitions without label of every component, each a joint transition alone.
void aux_unlabeled(const Context &ctx, std::vector<Transition> &out) {
    for (std::size_t i = 0; i < ctx.PHA.components().size(); ++i) {
        const Location &loc = ctx.PHA.components()[i].locations()[std::size_t(ctx.locations[i])];
        for (const Transition &t : loc.transitions()) {
            if (t.label().empty()) {
                out.push_back(aux_joint(ctx, {{i, &t}}));
            }
        }
    }
}

/// What the joint transitions of one location tuple share.
Context aux_context(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    // the slots of the inputs and the outputs of the components
    const std::vector<int64_t> offsets = priv_slot_offsets(PHA.input_binds());
    const std::vector<Tensor> outputs = priv_outputs(PHA, locations);
    return {PHA,
            locations,
            PHA.dim(),
            offsets.back(),
            offsets,
            outputs,
            priv_output_exprs(PHA, locations, outputs)};
}

/// The transitions of the labels, every component that knows one taking part.
void aux_labeled(const Context &ctx, std::vector<Transition> &out) {
    const LabelOccurrences occ = priv_label_occurrences(ctx.PHA);
    for (const auto &[label, components] : occ) {
        const std::vector<std::vector<const Transition *>> parts =
            priv_gather_transitions(ctx.PHA, ctx.locations, label, occ);
        // a label that cannot jump here adds none
        if (!parts.empty()) {
            aux_combinations(ctx, components, parts, out);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Transition>
ParallelHybridAutomaton::merge_transition_sets(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
    }

    // 1. what the transitions share
    const Context ctx = aux_context(*this, locations);
    // 2. the transitions without label, each alone
    std::vector<Transition> out;
    aux_unlabeled(ctx, out);
    // 3. the labels, every component that knows one taking part
    aux_labeled(ctx, out);
    return out;
}

std::optional<Transition> priv_instant_transition(const ParallelHybridAutomaton &PHA,
                                                  const std::vector<int64_t> &locations) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(PHA, locations);
    }

    // 1. the first instant transition without label of every component
    std::vector<std::pair<std::size_t, const Transition *>> parts;
    // 2. found component by component
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        const Location &loc = PHA.components()[i].locations()[std::size_t(locations[i])];
        for (const Transition &t : loc.transitions()) {
            if (t.label().empty() && t.is_instant()) {
                parts.emplace_back(i, &t);
                break;
            }
        }
    }
    // 3. one alone is a transition of the product already
    if (parts.size() < 2) {
        return std::nullopt;
    }
    // 4. their joint jump
    return aux_joint(aux_context(PHA, locations), parts);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
