// curve_profile - the velocities allowed along a road
//
// Syntax:
//           SpeedProfile v = constant_profile(velocity);
//           SpeedProfile v = curve_profile(speed_limit, radius, start, end);
//           SpeedProfile v = brake_profile(initial_speed);
//
// Inputs:
//           velocity - the largest velocity [m/s]
//           speed_limit - the velocity before and after the curve [m/s]
//           radius - the radius of the curve [m]
//           start - the position where the curve starts [m]
//           end - the position where it ends [m]
//           initial_speed - the velocity at the position 0 [m/s]
//
// Outputs:
//           v - the velocity allowed at a position for a lateral acceleration
//
// See also: cora/dynamics/markov_chain/traffic.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the velocity profiles of CORA are functions outside its classes.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless v is positive.
void aux_check_inputs(double v) {
    if (!(v > 0 && std::isfinite(v))) {
        CORA_FAIL(Error::wrong_value, std::string("the velocities and lengths must be positive"));
    }
}

/// The velocity allowed at a position for a lateral acceleration on a road with one curve.
double aux_curve(double speed_limit, double radius, double start, double end, double position,
                 double acceleration) {
    // the velocity in the curve and the length to brake to it
    const double a = std::abs(acceleration), curve = std::sqrt(a * radius);
    const double time = (speed_limit - curve) / a;
    const double length = 0.5 * a * time * time + curve * time;
    // before, in and after the curve
    if (position <= start - length) {
        return speed_limit;
    }
    if (position <= start) {
        return std::sqrt(speed_limit * speed_limit - 2 * (position - start + length) * a);
    }
    if (position <= end) {
        return curve;
    }
    return position <= end + length ? std::sqrt(curve * curve + 2 * (position - end) * a)
                                    : speed_limit;
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpeedProfile constant_profile(double velocity) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(velocity);
    }

    // 1. the same everywhere
    return [velocity](double, double) { return velocity; };
}

SpeedProfile curve_profile(double speed_limit, double radius, double start, double end) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(speed_limit);
        aux_check_inputs(radius);
        aux_check_inputs(end - start);
    }

    // 1. the velocity by the piece of the road
    return [=](double position, double acceleration) {
        return aux_curve(speed_limit, radius, start, end, position, acceleration);
    };
}

SpeedProfile brake_profile(double initial_speed) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(initial_speed);
    }

    // 1. v0^2 - 2 a s
    return [initial_speed](double position, double acceleration) {
        // standstill beyond the point where the braking ends
        const double square = initial_speed * initial_speed - 2 * position * std::abs(acceleration);
        return std::sqrt(square > 0 ? square : 0.0);
    };
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
