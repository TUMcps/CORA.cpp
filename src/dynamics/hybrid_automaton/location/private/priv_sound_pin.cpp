// priv_sound_pin - a hyperplane that a linear flow crosses near a time point
//
// Over the sets of a crossing the flow A x + v lies in the box F. If its speed n'f along the normal
// of the plane n'x = gamma has one sign and is at least m, a run passes the plane once, and from
// the set P at a time point it needs at most dist(P) / m to reach it, dist(P) the largest
// |n'x - gamma| over P. The crossing is then that set widened by the way of the flow in this time.
// A clock that reaches its guard at a step has the distance 0 up to rounding.
//
// Syntax:
//           std::optional<SoundPin> pin = priv_sound_pin(A, V, plane, dt, P0, first, last);
//
// Inputs:
//           A - the matrix of the flow x' = A x + v
//           V - the set of v
//           plane - the hyperplane
//           dt - the step size, of which 2^-10 is the most that the crossing may be off
//           P0 - the set at the start of the first window
//           first - the first window of the crossing
//           last - its last window
//
// Outputs:
//           pin - the time point, the radius that widens its set and the times of the crossing;
//             none if it is not certified
//
// See also: priv_sound_crossing

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the proof; CORA's potInt takes the time-point set without one
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/PinCrossingFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <cmath>
#include <cstddef>
#include <optional>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the flow A x + v over the bundle.
Box aux_flow_box(const HostVec &A, const FloatZono &V, const FloatBundle &B) {
    return priv_float_meet(B, [&](const FloatZono &Z) {
        return priv_float_box(priv_float_plus(priv_float_map(A, Z), V));
    });
}

/// The least speed along the normal in the box F, in one of the two directions; none without a
/// sign.
std::optional<double> aux_speed(const HostVec &normal, const Box &F) {
    double lo = 0, hi = 0;
    for (std::size_t k = normal.size(); k-- > 0;) {
        lo = lean_mul_lo(normal[k], normal[k], F.first[k], F.second[k]) + lo;
        hi = lean_mul_hi(normal[k], normal[k], F.first[k], F.second[k]) + hi;
    }
    if (0.0 < lo) {
        return lo;
    }
    return hi < 0.0 ? std::optional(-hi) : std::nullopt;
}

/// An upper bound of |n'x - gamma| over the bundle.
double aux_distance(const HostPlane &plane, const FloatBundle &B) {
    const double up = priv_float_support(B, plane.normal);
    const double down = priv_float_support(B, priv_float_negated(plane.normal));
    return lean_maximum(up - plane.offset, down + plane.offset);
}

/// The way r |F| that the flow in the box F moves in the time r.
HostVec aux_way(double r, const Box &F) {
    HostVec d(F.first.size());
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = r * lean_maximum(lean_absolute(F.first[i]), lean_absolute(F.second[i]));
    }
    return d;
}

/// The box of the flow over the windows [first, last].
Box aux_flow_box(const HostVec &A, const FloatZono &V, const FloatWindow *first,
                 const FloatWindow *last) {
    Box F = aux_flow_box(A, V, first->set);
    for (const FloatWindow *w = first + 1; w <= last; ++w) {
        priv_float_join(F, aux_flow_box(A, V, w->set));
    }
    return F;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<SoundPin> priv_sound_pin(const HostVec &A, const FloatZono &V, const HostPlane &plane,
                                       double dt, const FloatBundle &P0, const FloatWindow *first,
                                       const FloatWindow *last) {
    // 1. the box of the flow over the windows, and its least speed across the plane
    const Box F = aux_flow_box(A, V, first, last);
    const std::optional<double> speed = aux_speed(plane.normal, F);
    // 2. none without a sign
    if (!speed) {
        return std::nullopt;
    }
    // 3. the time to the plane from the start and from the end of the first window, the nearer one
    const double r0 = aux_distance(plane, P0) / *speed;
    const double r1 = aux_distance(plane, first->stop) / *speed;
    // 4. that time point, if it is near, and the way of the flow in this time
    const double r = r1 <= r0 ? r1 : r0, t = r1 <= r0 ? first->stop_time : first->start_time;
    return r <= std::ldexp(1.0, -10) * dt
               ? std::optional(SoundPin{r1 <= r0, aux_way(r, F), t - r, t + r})
               : std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
