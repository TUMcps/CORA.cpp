// crash_check - whether a follower reaches its leader
//
//           v' = 0 (v <= 0),  7 u (v < 7.32 or u < 0),  7 * 7.32 u / v (otherwise),  x' = v
//
// Both drive with their inputs for the horizon T, then, unless the follower has stopped, both
// brake with u = -1 up to 101 T in total. A crash is a change of the sign of the gap before the
// follower stops; the motion and the gap are solved in closed form piece by piece.
//
// Syntax:
//           bool crash = crash_check(follower, leader, follower_input, leader_input, horizon);
//
// Inputs:
//           follower - position and velocity of the follower (2)
//           leader - position and velocity of the leader (2)
//           follower_input - its acceleration as a share of 7 m/s^2
//           leader_input - the same of the leader
//           horizon - T > 0
//
// Outputs:
//           crash - whether the follower reaches the leader
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/crashCheck.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Motions -------------------------------------------------------------------------------------

/// The largest acceleration and the speed above which the power is limited.
constexpr double kAcceleration = 7.0, kChangeSpeed = 7.32;

/// A part of a motion from time t on: constant acceleration a, or v^2 = v0^2 + k (t - t0).
struct Piece {
    double t, x, v, a, k;
    double velocity(double s) const {
        return k != 0.0 ? std::sqrt(v * v + k * (s - t)) : v + a * (s - t);
    }
    double position(double s) const {
        const double d = s - t;
        if (k != 0.0) {
            const double end = velocity(s);
            return x + (end * end * end - v * v * v) * 2.0 / (3.0 * k);
        }
        return x + v * d + 0.5 * a * d * d;
    }
    double acceleration(double s) const { return k != 0.0 ? k / (2.0 * velocity(s)) : a; }
};

/// The motion of one vehicle from (x, v) at time t0 with the input u: its pieces, and the time
/// at which it comes to a stand, if it does.
struct Motion {
    std::vector<Piece> pieces;
    double stop = std::numeric_limits<double>::infinity();
    const Piece &at(double s) const {
        std::size_t i = pieces.size() - 1;
        while (i > 0 && pieces[i].t > s) {
            --i;
        }
        return pieces[i];
    }
};

/// The motion under the input u.
Motion aux_motion(double t0, double x, double v, double u) {
    if (v <= 0.0 || u == 0.0) {
        return {{{t0, x, v, 0.0, 0.0}}};
    }
    const double a = kAcceleration * u;
    if (u < 0.0) {
        const double stop = t0 - v / a;
        const double end = x + v * (stop - t0) + 0.5 * a * (stop - t0) * (stop - t0);
        return {{{t0, x, v, a, 0.0}, {stop, end, 0.0, 0.0, 0.0}}, stop};
    }
    const double k = 2.0 * kAcceleration * kChangeSpeed * u;
    if (v >= kChangeSpeed) {
        return {{{t0, x, v, 0.0, k}}};
    }
    const double change = t0 + (kChangeSpeed - v) / a;
    const Piece first{t0, x, v, a, 0.0};
    return {{first, {change, first.position(change), kChangeSpeed, 0.0, k}}};
}

/// The time in (t0, t1) at which the accelerations of the two pieces agree, if there is one.
std::optional<double> aux_stationary(const Piece &f, const Piece &l, double t0, double t1) {
    double s = std::numeric_limits<double>::quiet_NaN();
    if (f.k != 0.0 && l.k != 0.0) {
        const double slope = f.k * f.k * l.k - l.k * l.k * f.k;
        const double rest =
            l.k * l.k * (f.v * f.v - f.k * f.t) - f.k * f.k * (l.v * l.v - l.k * l.t);
        s = rest / slope;
    } else if (f.k != 0.0 || l.k != 0.0) {
        const Piece &power = f.k != 0.0 ? f : l;
        const double a = f.k != 0.0 ? l.a : f.a;
        const double v = power.k / (2.0 * a);
        if (v > 0.0) {
            s = power.t + (v * v - power.v * power.v) / power.k;
        }
    }
    return s > t0 && s < t1 ? std::optional<double>(s) : std::nullopt;
}

/// The root of the closing speed in [t0, t1], where it changes sign once.
double aux_root(const Piece &f, const Piece &l, double t0, double t1) {
    const bool rising = l.velocity(t1) - f.velocity(t1) > 0.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (t0 + t1);
        (((l.velocity(mid) - f.velocity(mid) > 0.0) == rising) ? t1 : t0) = mid;
    }
    return 0.5 * (t0 + t1);
}

/// Whether the gap leaves the side `ahead` in [t0, t1], on which both move by one piece.
bool aux_reaches(const Piece &f, const Piece &l, double t0, double t1, bool ahead) {
    std::vector<double> times{t0, t1};
    if (const auto s = aux_stationary(f, l, t0, t1)) {
        times.insert(times.begin() + 1, *s);
    }
    std::vector<double> extrema = times;
    for (std::size_t i = 0; i + 1 < times.size(); ++i) {
        const double before = l.velocity(times[i]) - f.velocity(times[i]);
        const double after = l.velocity(times[i + 1]) - f.velocity(times[i + 1]);
        if (before * after < 0.0) {
            extrema.push_back(aux_root(f, l, times[i], times[i + 1]));
        }
    }
    return std::any_of(extrema.begin(), extrema.end(), [&](double s) {
        const double gap = l.position(s) - f.position(s);
        return s > 0.0 && (ahead ? gap <= 0.0 : gap >= 0.0);
    });
}

/// Whether the gap leaves its side in [t0, t1], piece by piece.
bool aux_phase(const Motion &follower, const Motion &leader, double t0, double t1, bool ahead) {
    std::vector<double> breaks{t0, t1};
    for (const Motion *motion : {&follower, &leader}) {
        for (const Piece &piece : motion->pieces) {
            if (piece.t > t0 && piece.t < t1) {
                breaks.push_back(piece.t);
            }
        }
    }
    std::sort(breaks.begin(), breaks.end());
    for (std::size_t i = 0; i + 1 < breaks.size(); ++i) {
        const double mid = 0.5 * (breaks[i] + breaks[i + 1]);
        if (aux_reaches(follower.at(mid), leader.at(mid), breaks[i], breaks[i + 1], ahead)) {
            return true;
        }
    }
    return false;
}


// The Two Phases ----------------------------------------------------------------------------------

/// Whether the follower reaches the leader after the horizon, both braking.
bool aux_braking(const Motion &first, const Motion &second, double horizon, bool ahead) {
    const Motion braking = aux_motion(horizon, first.at(horizon).position(horizon),
                                      first.at(horizon).velocity(horizon), -1.0);
    const Motion braked = aux_motion(horizon, second.at(horizon).position(horizon),
                                     second.at(horizon).velocity(horizon), -1.0);
    return aux_phase(braking, braked, horizon, std::min(101.0 * horizon, braking.stop), ahead);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the states are (2) and finite, and the horizon is positive.
void aux_check_inputs(const Tensor &follower, const Tensor &leader, double follower_input,
                      double leader_input, double horizon) {
    for (const Tensor *state : {&follower, &leader}) {
        if (!(state->ndim() == 1 && state->size(0) == 2)) {
            CORA_FAIL(Error::dimension_mismatch, "a state is (position, velocity)");
        }
        for (const double v : state->data()) {
            if (!std::isfinite(v)) {
                CORA_FAIL(Error::wrong_value, "a state must be finite");
            }
        }
    }
    if (!(std::isfinite(follower_input) && std::isfinite(leader_input))) {
        CORA_FAIL(Error::wrong_value, "the inputs must be finite");
    }
    if (!(horizon > 0.0 && std::isfinite(horizon))) {
        CORA_FAIL(Error::wrong_value, "the horizon must be positive and finite");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool crash_check(const Tensor &follower, const Tensor &leader, double follower_input,
                 double leader_input, double horizon) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(follower, leader, follower_input, leader_input, horizon);
    }

    // 1. both vehicles with their inputs
    const std::vector<double> f = follower.data();
    const std::vector<double> l = leader.data();
    const Motion first = aux_motion(0.0, f[0], f[1], follower_input);
    // 2. the leader, and which of the two is ahead
    const Motion second = aux_motion(0.0, l[0], l[1], leader_input);
    const bool ahead = l[0] - f[0] >= 0.0;
    // 3. up to the horizon, or until the follower stands
    if (aux_phase(first, second, 0.0, std::min(horizon, first.stop), ahead)) {
        return true;
    }
    // 4. then both brake until the follower stands, for at most 100 horizons
    return first.stop > horizon && aux_braking(first, second, horizon, ahead);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
