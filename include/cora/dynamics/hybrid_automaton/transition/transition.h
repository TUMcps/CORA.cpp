// transition - the class of jumps of a hybrid automaton
//
//           x in guard  =>  x+ = r(x, u), to the location target
//
// When the state reaches the guard, it may jump to the location `target` (0-based), mapped by the
// reset r: a linear reset A x + B u + c or a nonlinear reset f(x, u). A guard is a polytope or a
// level set; an interval is held as the polytope of its sides, and a hyperplane with inequalities
// is a polytope with one equality. A guard without constraints (the whole space) fires at once
// (an instant transition). The label synchronizes the transitions of the components of a parallel
// hybrid automaton: those of one label jump together; "" for none.
//
// Syntax:
//           Transition trans(guard, reset, target);
//           Transition trans(guard, reset, target, label);
//           Transition trans(box, reset, target);
//
// Inputs:
//           guard - the region in which the transition may fire: a polytope or a level set, of the
//             dimension of the state before the jump
//           box - an interval as the guard; it is held as the polytope of its sides
//           reset - the reset of the jump, a LinearReset or a NonlinearReset
//           target - the location after the jump, numbered from 0
//           label - the synchronization label, any string; optional, default: "" (none)
//
// Outputs:
//           trans - the transition that jumps to target from every state in the guard, mapped by
//             the reset
//
// See also: location.h, linear_reset.h, nonlinear_reset.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@transition/transition.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

/// The reset of a transition: linear or nonlinear.
using Reset = std::variant<LinearReset, NonlinearReset>;

/// The number of states before the jump of a reset.
inline int64_t reset_pre_state_dim(const Reset &r) {
    return std::visit([](const auto &x) { return x.pre_state_dim(); }, r);
}

/// The number of states after the jump of a reset.
inline int64_t reset_post_state_dim(const Reset &r) {
    return std::visit([](const auto &x) { return x.post_state_dim(); }, r);
}

/// The number of inputs of a reset.
inline int64_t reset_input_dim(const Reset &r) {
    return std::visit([](const auto &x) { return x.input_dim(); }, r);
}

/// The images of the points x (..., n) under a reset, with the inputs u.
inline Tensor reset_evaluate(const Reset &r, const Tensor &x,
                             const std::optional<Tensor> &u = std::nullopt) {
    return std::visit([&](const auto &s) { return s.evaluate(x, u); }, r);
}

/// The image of the set X under a reset (an enclosure for a nonlinear one), with the inputs U.
inline sets::Set reset_evaluate(const Reset &r, const sets::ContSet &X,
                                const std::optional<sets::Zonotope> &U = std::nullopt) {
    return std::visit([&](const auto &s) { return sets::Set(s.evaluate(X, U)); }, r);
}

/// A jump of a hybrid automaton: a guard, a reset, a target location and a label.
class Transition {
  private:
    // Data ----------------------------------------------------------------------------------------

    Region guard_;      ///< the region in which the transition may fire
    Reset reset_;       ///< the reset map applied by the jump
    int64_t target_;    ///< the index of the target location
    std::string label_; ///< the synchronization label; "" for none

  public:
    // Construction --------------------------------------------------------------------------------

    /// The jump to the location `target` (0-based) through `guard`, mapped by `reset`, with the
    /// synchronization label `label`; the dimension of the guard is that of the state before it.
    Transition(Region guard, Reset reset, int64_t target, std::string label = "");

    /// The transition of an interval guard, a reset, the target location and a label.
    Transition(const sets::Interval &guard, Reset reset, int64_t target, std::string label = "");

    /// Whether the guard is the whole space: the transition fires at once.
    bool is_instant() const;


    // Basic ---------------------------------------------------------------------------------------

    /// The guard of the transition.
    const Region &guard() const noexcept { return guard_; }

    /// The reset of the transition.
    const Reset &reset() const noexcept { return reset_; }

    /// The index of the target location.
    int64_t target() const noexcept { return target_; }

    /// The synchronization label; "" for none.
    const std::string &label() const noexcept { return label_; }


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const Transition &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const Transition &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const Transition &other, Tol tol = std::nullopt) const;

    /// The transition of n states in N states: the guard on the states state_bind, the reset lifted
    /// (LinearReset::lift); the target and the label stay.
    Transition lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                    const std::vector<int64_t> &input_bind, bool identity) const;

    /// The joint jump of lifted transitions: the guards intersected, the resets added with the
    /// identity on id_states (nonlinear if one is), to `target`, with the label of the first.
    static Transition synchronize(const std::vector<Transition> &transitions,
                                  const std::vector<int64_t> &id_states, int64_t target);
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
