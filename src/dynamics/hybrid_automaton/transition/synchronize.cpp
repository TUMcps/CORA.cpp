// synchronize - the joint jump of lifted transitions
//
// Transitions of one label, lifted to the joint state without identity (each reset maps the states
// of its component and sets the others to 0), jump together: the guard is the intersection of the
// guards, the reset the sum of the resets plus the identity on id_states (the states of the
// components that do not jump). If one reset is nonlinear, all become nonlinear first.
//
// Raises Error::wrong_value if there is no transition; as the synchronize of the resets does.
//
// Syntax:
//           trans = Transition::synchronize(transitions, id_states, target);
//
// Inputs:
//           transitions - lifted transitions of one dimension and one input space
//           id_states - the states that keep their values (0-based)
//           target - the location of the joint jump
//
// Outputs:
//           trans - the joint transition, with the label of the first
//
// See also: Transition::lift, LinearReset::synchronize, NonlinearReset::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@transition/synchronize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_regions.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of the resets: linear if all are, else all as nonlinear resets.
Reset aux_reset(const std::vector<Transition> &transitions, const std::vector<int64_t> &id_states) {
    const bool linear =
        std::all_of(transitions.begin(), transitions.end(), [](const Transition &t) {
            return std::holds_alternative<LinearReset>(t.reset());
        });
    if (linear) {
        std::vector<LinearReset> resets;
        resets.reserve(transitions.size());
        for (const Transition &t : transitions) {
            resets.push_back(std::get<LinearReset>(t.reset()));
        }
        return LinearReset::synchronize(resets, id_states);
    }
    std::vector<NonlinearReset> resets;
    resets.reserve(transitions.size());
    for (const Transition &t : transitions) {
        const auto *L = std::get_if<LinearReset>(&t.reset());
        resets.push_back(L ? L->nonlinear_reset() : std::get<NonlinearReset>(t.reset()));
    }
    return NonlinearReset::synchronize(resets, id_states);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if there is no transition to synchronize.
void aux_check_inputs(const std::vector<Transition> &transitions) {
    if (transitions.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("synchronize needs at least one transition"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Transition Transition::synchronize(const std::vector<Transition> &transitions,
                                   const std::vector<int64_t> &id_states, int64_t target) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(transitions);
    }

    // 1. the guard: the intersection of the guards
    Region guard = transitions.front().guard();
    // 2. intersected with the guards of the others
    for (std::size_t i = 1; i < transitions.size(); ++i) {
        guard = priv_region_intersect(guard, transitions[i].guard());
    }
    // 3. the reset: the sum, the identity on the states that do not jump
    Reset reset = aux_reset(transitions, id_states);
    // 4. the joint transition
    return Transition(std::move(guard), std::move(reset), target, transitions.front().label());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
