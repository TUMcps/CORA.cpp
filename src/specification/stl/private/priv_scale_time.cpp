// priv_scale_time - the windows of a formula moved to multiples of a time step
//
// A bound b of a window becomes b / dt steps. Where both bounds are multiples of dt (up to
// numerics::kStepMultiple) they are rounded; otherwise until and finally shrink to the multiples
// inside the window (ceil, floor), release and globally grow to those outside (floor, ceil), and
// a next by a delay between two multiples becomes a globally over both. An until or finally
// whose window holds no multiple becomes false (no step can satisfy it). The steps count as unit
// each: 1 for sampled time, dt to keep times. Under a negation a shrunk window would make the
// formula weaker, so a negated temporal formula is first put into negation normal form.
//
// Syntax:
//           Stl psi = priv_scale_time(phi, dt, unit);
//
// Inputs:
//           phi - a formula
//           dt - the time step, positive
//           unit - what one step becomes: 1 or dt
//
// Outputs:
//           psi - the formula with its windows on multiples of dt, times unit
//
// See also: sampled_time, consistent_time_step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA.cpp only: the step shared by sampledTime (aux_scaleTime) and consistentTimeStep

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_scale_time.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/stl/private/priv_temporal.h"

#include <cmath>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a bound counted in steps is a whole number of them (an infinite one is).
bool aux_whole(double v) { return !(std::abs(std::round(v) - v) > numerics::kStepMultiple); }

/// The window of the operator in steps, times unit: rounded where both bounds are multiples,
/// else shrunk to the multiples inside (inward) or grown to those outside.
StlInterval aux_window(const Stl &phi, double dt, double unit, bool inward) {
    const double scale = 1.0 / dt;
    const double from = scale * phi.from(), to = scale * phi.to();
    if (aux_whole(from) && aux_whole(to)) {
        return {std::round(from) * unit, std::round(to) * unit};
    }
    return inward ? StlInterval(std::ceil(from) * unit, std::floor(to) * unit)
                  : StlInterval(std::floor(from) * unit, std::ceil(to) * unit);
}

/// A next on a multiple stays a next; between two multiples it becomes a globally over both.
Stl aux_next(const Stl &phi, const Stl &l, double dt, double unit) {
    const double from = (1.0 / dt) * phi.from();
    if (aux_whole(from)) {
        return l.next(std::round(from) * unit);
    }
    return l.globally(StlInterval(std::floor(from) * unit, std::ceil(from) * unit));
}

/// A temporal operator with a window: until and finally shrink, release and globally grow.
Stl aux_windowed(const Stl &phi, const Stl &l, double dt, double unit) {
    const StlKind k = phi.kind();
    const bool inward = k == StlKind::until || k == StlKind::finally;
    const StlInterval w = aux_window(phi, dt, unit, inward);
    if (inward && w.is_empty_object()) {
        return Stl(false);
    }
    if (k == StlKind::until || k == StlKind::release) {
        const Stl r = priv_scale_time(phi.rhs(), dt, unit);
        return priv_temporal(k, l, &r, w);
    }
    return priv_temporal(k, l, nullptr, w);
}

/// Whether a negation stands over a temporal operator.
bool aux_negates_temporal(const Stl &phi) {
    if (!phi.temporal()) {
        return false;
    }
    const StlKind k = phi.kind();
    if (k == StlKind::not_) {
        return true;
    }
    const bool two =
        k == StlKind::and_ || k == StlKind::or_ || k == StlKind::until || k == StlKind::release;
    return aux_negates_temporal(phi.lhs()) || (two && aux_negates_temporal(phi.rhs()));
}

/// The windows of a formula without negated temporal operators, moved.
Stl aux_scale(const Stl &phi, double dt, double unit) {
    // 1. a formula without temporal operators keeps its times
    if (!phi.temporal()) {
        return phi;
    }
    // 2. the (first) operand scaled
    const Stl l = aux_scale(phi.lhs(), dt, unit);
    // 3. the connectives keep their form, the temporal operators get new windows
    switch (phi.kind()) {
    case StlKind::not_:
        return l.not_();
    case StlKind::and_:
        return l.and_(aux_scale(phi.rhs(), dt, unit));
    case StlKind::or_:
        return l.or_(aux_scale(phi.rhs(), dt, unit));
    case StlKind::next:
        return aux_next(phi, l, dt, unit);
    default:
        return aux_windowed(phi, l, dt, unit);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl priv_scale_time(const Stl &phi, double dt, double unit) {
    // 1. under a negation a shrunk window would weaken the formula: then negation normal form first
    const Stl psi = aux_negates_temporal(phi) ? phi.negation_normal_form() : phi;
    // 2. the windows moved
    return aux_scale(psi, dt, unit);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
