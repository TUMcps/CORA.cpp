// priv_sound_crossing - the jumps out of a stay, for the proven hybrid reach
//
// Every run that leaves a location does so in a set of the stay that meets a guard. The sets that
// may meet one guard one after the other form a crossing; its part in the guard is enclosed per
// basis and mapped by the reset, at every time from the start of the first set to the end of the
// last. A linear flow that passes a hyperplane guard fast enough is pinned to the time point there
// (priv_sound_pin), else the sets whose flow points inward are left out.
//
// Syntax:
//           std::vector<SoundJump> jumps = priv_sound_jumps(loc, X0, windows, method, check_flow);
//
// See also: priv_sound_visit, priv_sound_flow, priv_float_con_zonotope

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/GuardCrossingsFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The location on the host ------------------------------------------------------------------------

/// A transition: the rows of its guard, the reset x+ = W x + w and the target.
struct SoundTransition {
    HostRows guard;
    HostVec W, w;
    int64_t target = 0;
    bool followed = true; ///< whether the target is not a final location
};

/// A location: its invariant, its transitions and, for a linear flow, x' = A x + v with v in V.
struct SoundLocation {
    int64_t n = 0;
    HostRows invariant;
    std::vector<SoundTransition> transitions;
    std::optional<HostVec> A;
    FloatZono V;
    double time_step = 0;
};

/// A jump: the set after the reset, the target, and its times in the stay.
struct SoundJump {
    FloatBundle set;
    int64_t target = 0;
    double start_time = 0, stop_time = 0;
};

/// A hyperplane normal'x = offset.
struct HostPlane {
    HostVec normal;
    double offset = 0;
};


// The guards --------------------------------------------------------------------------------------

/// Whether the bundle certainly misses the rows: one of them lies strictly beyond a member.
bool priv_float_misses(const FloatBundle &B, const HostRows &rows);

/// A crossing pinned to a time point: the end of the first window of the crossing or its start, the
/// radius of the box that widens the set there, and the times of the crossing.
struct SoundPin {
    bool at_end = true;
    HostVec radius;
    double start_time = 0, stop_time = 0;
};

/// The crossing of the plane by the flow x' = A x + v, v in V, over the windows [first, last], P0
/// the set at the start: at the start or the end of the first one. None where the speed across the
/// plane has no sign or the crossing may be off by more than 2^-10 of the step size dt.
std::optional<SoundPin> priv_sound_pin(const HostVec &A, const FloatZono &V, const HostPlane &plane,
                                       double dt, const FloatBundle &P0, const FloatWindow *first,
                                       const FloatWindow *last);

/// The constrained zonotopes that a guard cut boxes, per basis.
using CutSets = std::vector<std::vector<FloatConZono>>;

/// The part of the union of the sets in the guard, one member per basis; none if it is certainly
/// empty. The plane is that of a guard that is a hyperplane alone.
std::optional<FloatBundle> priv_sound_cut(const std::vector<FloatBundle> &sets,
                                          const HostRows &guard,
                                          const std::optional<HostPlane> &plane,
                                          const alg::GuardIntersect &method,
                                          CutSets *cuts = nullptr);

/// The bases that the method encloses in.
const std::vector<alg::Enclose> &priv_enclose_of(const alg::GuardIntersect &method);

/// Why the proven reach does not cover the guard intersection or intersect_invariant; "" if it
/// does.
std::string priv_sound_method_refusal(const alg::HybridStandard &a);

/// The jumps from the windows of a stay from X0.
std::vector<SoundJump> priv_sound_jumps(const SoundLocation &loc, const FloatBundle &X0,
                                        const std::vector<FloatWindow> &windows,
                                        const alg::GuardIntersect &method, bool check_flow);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
