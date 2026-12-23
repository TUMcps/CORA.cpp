// priv_reach_standard_sound - the steps of "standard" with sound rounding, for one system
//
// The steps of priv_verify_zonotope_step at one step size, whose enclosures are computed once. The
// set over a step is made from the zonotope at its start, and the varying input's solution grows by
// its image under e^{A t_k} and is never mapped again, so no set wraps. After a step the varying
// input's generators are reduced: all but the (zonotope_order - 1) n of largest metric join the
// box, which counts for the last n of the order; the sets of the step still hold the generators
// that it added. Bit for bit at nearest on the lean backend, but for one departure: a set that is
// not finite is Error::reach_set_explosion, where CORALean returns it.
//
// Syntax:
//           StandardSoundSteps steps(sys, X0, U, time_step, t_final, zonotope_order);
//           Zonotope R = steps.next();
//           Zonotope X = steps.time_point();
//           auto sets = priv_standard_sound_step(stepper, L, count, state);
//
// Inputs:
//           sys - the system, on the CPU in double precision
//           X0 - initial set
//           U - input set of sys.B(), none: no input
//           time_step - step size
//           t_final - the horizon, for the choice of a Lyapunov weight only
//           zonotope_order - order of the varying input's solution
//           stepper - the steps of the system
//           L - the enclosures of the step size, in full
//           count - the generators of the varying input that a state keeps
//           state - the state at the start of the step, replaced by the one at its end
//
// Outputs:
//           R - the set over the step, the box as n generators; X is the set at its end
//           sets - both sets with their boxes; none if the step has no enclosure
//
// See also: priv_verify_zonotope_step, alg::Standard
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, without the rounding errors
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace cora::dynamics {

/// The sets of a step in the state space: over it and at its end.
struct StandardSoundSets {
    VerifyZono interval, point;
};

/// The generators of the varying input that a state keeps: the order without the box's n.
int64_t priv_standard_sound_count(int zonotope_order, int64_t n);

/// One step from the state, which is then the reduced one at its end; none if it has no enclosure.
std::optional<StandardSoundSets> priv_standard_sound_step(const VerifyZonotopeStepper &stepper,
                                                          const VerifyZonoStepCache &L,
                                                          int64_t count, VerifyZonoState &state);

/// What keeps the steps from reading the system and its sets, for a message: a batch, a gradient,
/// single precision or a GPU; nullptr if nothing does.
const char *priv_standard_sound_obstacle(const LinearSys &sys, const sets::Zonotope &X0,
                                         const std::optional<sets::Zonotope> &U);

/// The steps one at a time, for callers that stop early.
class StandardSoundSteps {
  public:
    /// The enclosures of the step size; raises if one of them is not computed.
    StandardSoundSteps(const LinearSys &sys, const sets::Zonotope &X0,
                       const std::optional<sets::Zonotope> &U, double time_step, double t_final,
                       int zonotope_order, alg::Curvature curvature = alg::Curvature::automatic);

    /// The set at the start of the next step (X0 before the first).
    const sets::Zonotope &time_point() const noexcept { return time_point_; }

    /// Advances one step; returns the set over it, time_point() is then its end. Raises
    /// Error::reach_set_explosion if a set is not finite.
    sets::Zonotope next();

  private:
    std::unique_ptr<VerifyZonotopeStepper> stepper_;
    const VerifyZonoStepCache *level_ = nullptr; // in the stepper
    int64_t count_;
    VerifyZonoState state_;
    sets::Zonotope time_point_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
