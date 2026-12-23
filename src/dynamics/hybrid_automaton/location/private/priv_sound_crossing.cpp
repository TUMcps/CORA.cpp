// priv_sound_crossing - the jumps out of a stay, for the proven hybrid reach
//
// Every run that leaves a location does so in a set of the stay that meets a guard. The sets that
// may meet one guard one after the other form a crossing; its part in the guard is enclosed per
// basis and mapped by the reset, at every time from the start of the first set to the end of the
// last. For a linear flow at a hyperplane guard the sets whose flow points inward are left out: a
// row of the invariant tells which side is inward, and the flow over the set on the plane is
// bounded. This comes first, as a stay starts on the guard that it came through. If sets are left
// and the flow is fast enough, the crossing is pinned to the time point there (priv_sound_pin).
//
// Syntax:
//           std::vector<SoundJump> jumps = priv_sound_jumps(loc, X0, windows, method, check_flow);
//
// Inputs:
//           loc - the location on the host
//           X0 - the start set of the stay
//           windows - the sets over its steps
//           method - the guard intersection
//           check_flow - whether sets with an inward flow are left out
//
// Outputs:
//           jumps - the sets after the resets with their targets and times
//
// See also: priv_sound_visit, priv_sound_cut, priv_sound_pin

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/GuardCrossingsFloat.lean
// CORALean: HybridDynamics/Operations/CheckFlowFloat.lean
// CORALean: HybridDynamics/Operations/LocationGuardOrientFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The guards --------------------------------------------------------------------------------------

/// Whether a row lies strictly beyond the zonotope, b < -h(-a); an equality is its two halves.
bool aux_row_beyond(const FloatZono &Z, const HostRows &P) {
    for (std::size_t i = 0; i < P.A.size(); ++i) {
        if (P.b[i] < -priv_float_support(Z, priv_float_negated(P.A[i]))) {
            return true;
        }
    }
    for (std::size_t i = 0; i < P.Ae.size(); ++i) {
        if (P.be[i] < -priv_float_support(Z, priv_float_negated(P.Ae[i])) ||
            priv_float_support(Z, P.Ae[i]) < P.be[i]) {
            return true;
        }
    }
    return false;
}

/// The pairs of a followed transition and a window that may meet.
GuardHits aux_hits(const SoundLocation &loc, const std::vector<FloatWindow> &windows) {
    GuardHits hits;
    for (std::size_t g = 0; g < loc.transitions.size(); ++g) {
        const SoundTransition &t = loc.transitions[g];
        for (std::size_t j = 0; t.followed && j < windows.size(); ++j) {
            if (!priv_float_misses(windows[j].set, t.guard)) {
                hits.transitions.push_back(int64_t(g));
                hits.sets.push_back(int64_t(j));
            }
        }
    }
    return hits;
}


// The flow at the plane ---------------------------------------------------------------------------

/// The plane with the invariant on the side normal'x <= offset, by a row of the invariant; none if
/// no row tells.
std::optional<HostPlane> aux_oriented(const HostRows &invariant, const HostPlane &plane) {
    const auto inside = [&](const HostPlane &p) {
        for (std::size_t i = 0; i < invariant.A.size(); ++i) {
            if (invariant.A[i] == p.normal && invariant.b[i] <= p.offset) {
                return true;
            }
        }
        return false;
    };
    const HostPlane turned{priv_float_negated(plane.normal), -plane.offset};
    return inside(plane)    ? std::optional(plane)
           : inside(turned) ? std::optional(turned)
                            : std::nullopt;
}

/// Whether the flow may point out of the invariant at some state of Z on the plane.
bool aux_may_leave(const SoundLocation &loc, const HostPlane &plane, const FloatZono &Z) {
    const FloatZono on_plane = priv_float_project(Z, plane.normal, plane.offset);
    // the flow at the center, then an upper bound over the set
    const FloatZono flow = priv_float_map(*loc.A, on_plane);
    HostVec center = flow.c;
    for (std::size_t i = 0; i < center.size(); ++i) {
        center[i] = center[i] + loc.V.c[i];
    }
    return !(priv_float_dot(plane.normal, center) <= 0.0) ||
           !(priv_float_support(priv_float_plus(flow, loc.V), plane.normal) < 0.0);
}

/// Whether a run may leave the invariant through the plane in the bundle: no row orients the plane,
/// or the flow of no member is certainly inward.
bool aux_keep(const SoundLocation &loc, const std::optional<HostPlane> &oriented,
              const FloatBundle &B) {
    return !oriented || std::all_of(B.begin(), B.end(), [&](const FloatZono &Z) {
        return aux_may_leave(loc, *oriented, Z);
    });
}


// A crossing --------------------------------------------------------------------------------------

/// The sets of a crossing that are cut, and its times.
struct Crossing {
    std::vector<FloatBundle> sets;
    double start_time = 0, stop_time = 0;
};

/// The bundle widened by the box [-radius, radius], member by member.
FloatBundle aux_widened(const FloatBundle &B, const HostVec &radius) {
    const FloatZono box = priv_float_of_box({priv_float_negated(radius), radius});
    FloatBundle out;
    for (const FloatZono &Z : B) {
        out.push_back(priv_float_plus(Z, box));
    }
    return out;
}

/// The crossing of the windows of the group: pinned, or its sets, those with an inward flow left
/// out.
Crossing aux_crossing(const SoundLocation &loc, const FloatBundle &X0,
                      const std::vector<FloatWindow> &windows, const GuardGroup &group,
                      const std::optional<HostPlane> &plane, bool check_flow) {
    // every window, but for those with an inward flow; no crossing if none is left
    const auto j0 = std::size_t(group.sets.front());
    const FloatWindow *first = &windows[j0], *last = &windows[std::size_t(group.sets.back())];
    Crossing out{{}, first->start_time, first->stop_time};
    const bool filter = plane && loc.A && check_flow;
    const std::optional<HostPlane> oriented =
        filter ? aux_oriented(loc.invariant, *plane) : std::nullopt;
    for (const FloatWindow *w = first; w <= last; ++w) {
        out.stop_time = lean_maximum(out.stop_time, w->stop_time);
        if (!filter || aux_keep(loc, oriented, w->set)) {
            out.sets.push_back(w->set);
        }
    }
    // the time point where a linear flow certainly passes the plane
    if (plane && loc.A && !out.sets.empty()) {
        const FloatBundle &P0 = j0 == 0 ? X0 : windows[j0 - 1].stop;
        if (const auto pin =
                priv_sound_pin(*loc.A, loc.V, *plane, loc.time_step, P0, first, last)) {
            return {{aux_widened(pin->at_end ? first->stop : P0, pin->radius)},
                    pin->start_time,
                    pin->stop_time};
        }
    }
    return out;
}

/// W Z + w for every member.
FloatBundle aux_reset(const SoundTransition &t, const FloatBundle &B) {
    FloatBundle out;
    for (const FloatZono &Z : B) {
        out.push_back(priv_float_plus(priv_float_map(t.W, Z), priv_float_point(t.w)));
    }
    return out;
}

/// The jump through the guard of a group of windows; none if no run crosses there.
std::optional<SoundJump> aux_jump(const SoundLocation &loc, const FloatBundle &X0,
                                  const std::vector<FloatWindow> &windows, const GuardGroup &group,
                                  const alg::GuardIntersect &method, bool check_flow) {
    const SoundTransition &t = loc.transitions[std::size_t(group.transition)];
    // the plane of a guard that is a hyperplane alone
    const bool hyperplane = t.guard.A.empty() && t.guard.Ae.size() == 1;
    const std::optional<HostPlane> plane =
        hyperplane ? std::optional(HostPlane{t.guard.Ae.front(), t.guard.be.front()})
                   : std::nullopt;
    // the sets that are cut, and their part in the guard after the reset
    const Crossing c = aux_crossing(loc, X0, windows, group, plane, check_flow);
    const std::optional<FloatBundle> cut =
        c.sets.empty() ? std::nullopt : priv_sound_cut(c.sets, t.guard, plane, method);
    return cut ? std::optional(SoundJump{aux_reset(t, *cut), t.target, c.start_time, c.stop_time})
               : std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_float_misses(const FloatBundle &B, const HostRows &rows) {
    // 1. a row beyond one member is beyond the bundle
    return std::any_of(B.begin(), B.end(),
                       [&](const FloatZono &Z) { return aux_row_beyond(Z, rows); });
}

std::vector<SoundJump> priv_sound_jumps(const SoundLocation &loc, const FloatBundle &X0,
                                        const std::vector<FloatWindow> &windows,
                                        const alg::GuardIntersect &method, bool check_flow) {
    // 1. the crossings: neighbouring windows that may meet one guard
    const std::vector<GuardGroup> groups = priv_guard_groups(aux_hits(loc, windows));
    std::vector<SoundJump> jumps;
    // 2. the jump of each
    for (const GuardGroup &group : groups) {
        if (auto jump = aux_jump(loc, X0, windows, group, method, check_flow)) {
            jumps.push_back(std::move(*jump));
        }
    }
    // 3. the jumps
    return jumps;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
