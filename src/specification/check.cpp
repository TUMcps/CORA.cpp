// check - whether a set, a sequence of sets, a reach set or points satisfy a specification
//
// A safe set S holds for R if S contains R; an unsafe set S if S and R do not intersect; an
// invariant S if they intersect. Both are the set classes' own operations through the binary
// registry, so the exactness is theirs; a pair of classes without an operation is Error::noops. A
// custom specification asks its predicate, once for the whole set; a logic one is
// Error::not_supported (it is checked on traces). A timed specification holds for a set that exists
// outside its window, and needs the time of R (Error::special_error). A reach set is checked step
// by step, in the window only if there is one; a window outside the horizon is a violation. The
// points form converts the set to a polytope (Error::noops for a class that has no conversion).
//
// A set or a point that is checked and has a NaN raises Error::reach_set_explosion, and so does an
// infinite center or generator; the infinite bounds of an interval or a polytope are meant. A
// custom predicate gets the set as it is.
//
// Syntax:
//           ok = spec.check(R);
//           ok = spec.check(R, {t0, t1});
//           ok = spec.check(reach_set);
//           ok = spec.check(reach_set, tol);
//           ok = spec.check_points(points);
//           ok = spec.check_points(points, times);
//
// Inputs:
//           spec - a specification, with a set for check_points
//           R - a set of the dimension of the set of the specification, not a batch
//           t0 - start of the time R exists over
//           t1 - end of the time R exists over, t0 <= t1
//           reach_set - a ReachSet of sets; its time_interval sets if it has any, else its
//             time_point sets
//           tol - tolerance of the time comparisons, nonnegative; default: the repository tolerance
//           points - the points (N, n), one per row
//           times - the time of each point: none, one for all, or one per point (N); a timed
//             specification needs them
//
// Outputs:
//           ok - whether R, every step of the reach set, or every point satisfies the specification
//
// See also: Specification::first_violation, Polytope::contains, Polytope::is_intersecting

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: specification/@specification/check.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/registry.h"
#include "cora/specification/specification.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "specification/private/priv_polytope_of.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


using namespace cora::sets;
using namespace cora::dynamics;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Time windows ------------------------------------------------------------------------------------

/// Whether the windows [a0, a1] and [b0, b1] intersect, up to tol.
bool aux_overlap(const TimeSpan &a, const TimeSpan &b, double tol) {
    return a.first <= b.second + tol && b.first <= a.second + tol;
}

/// Whether the instant t lies in the window, up to tol.
bool aux_contains(const TimeSpan &window, double t, double tol) {
    return window.first - tol <= t && t <= window.second + tol;
}

/// The time of step j of a reach set: stored with the step, else j times the time step.
template <class S>
double aux_step_time(const ReachSet<S> &R, std::size_t j) {
    return R.time.empty() ? static_cast<double>(j) * R.time_step : R.time[j];
}


// Steps -------------------------------------------------------------------------------------------

/// Whether the set R satisfies a set specification of the given type: the set classes decide,
/// through the unchecked forms of the registry.
bool aux_check_set(const ContSet &S, const ContSet &R, SpecType type) {
    const BinaryOp op = type == SpecType::safe_set ? BinaryOp::contains : BinaryOp::is_intersecting;
    // not under the input checks: a nested entry does not check, and the operands must fit
    sets::detail::check_operands(op, S, R, std::nullopt);
    // a NaN compares false: the set would lie in any halfspace, and meet none
    sets::priv_check_finite(R);
    if (type == SpecType::safe_set) {
        return sets::detail::contains_impl(S, R, std::nullopt);
    }
    const bool intersecting = sets::detail::is_intersecting_impl(S, R, std::nullopt);
    return type == SpecType::invariant ? intersecting : !intersecting;
}

/// The point i of the (N, n) points, as a vector; one that is not finite has no answer.
Tensor aux_point(const Tensor &points, const std::vector<double> &data, std::size_t i) {
    const int64_t n = points.shape()[1];
    const std::vector<double> row(data.begin() + i * n, data.begin() + (i + 1) * n);
    if (!std::all_of(row.begin(), row.end(), [](double x) { return std::isfinite(x); })) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the point " + std::to_string(i) +
                      " has NaN or infinite entries, so the specification has no answer on it");
    }
    return Tensor::like(points, row, {n});
}

/// Whether every set satisfies the specification, ok(set, window) deciding for one.
template <class S, class F>
bool aux_all_hold(const std::vector<S> &sets, const F &ok) {
    for (const S &set : sets) {
        if (!ok(set, std::nullopt)) {
            return false;
        }
    }
    return true;
}

/// Whether the sets of the steps that meet the window satisfy the specification, each against the
/// set that stands for it; a window outside the horizon is a violation, and the window of one
/// instant takes the time point on the border of the step.
template <class S, class F>
bool aux_window_holds(const ReachSet<S> &R, const std::vector<S> &sets, const TimeSpan &window,
                      double tol, const F &ok) {
    const bool intervals = !R.time_interval.empty();
    const std::size_t K = sets.size();
    const auto time_at = [&](std::size_t j) { return aux_step_time(R, j); };
    if (K == 0 || !aux_overlap(window, {time_at(0), time_at(intervals ? K : K - 1)}, tol)) {
        return false;
    }
    for (std::size_t j = 0; j < K; ++j) {
        const TimeSpan step{time_at(j), intervals ? time_at(j + 1) : time_at(j)};
        if (!aux_overlap(window, step, tol)) {
            continue;
        }
        const ContSet *set = &static_cast<const ContSet &>(sets[j]);
        TimeSpan at = step;
        if (intervals &&
            window.second <= window.first) { // one instant: the time point on the border
            const std::size_t k = within_tol(window.first, step.first, tol)    ? j
                                  : within_tol(window.first, step.second, tol) ? j + 1
                                                                               : K + 1;
            if (k < R.time_point.size()) {
                set = &static_cast<const ContSet &>(R.time_point[k]);
                at = {time_at(k), time_at(k)};
            }
        }
        if (!ok(*set, at)) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Specification::check_points are wrong.
void aux_check_inputs(SpecType type, const Tensor &points, const std::vector<double> &times,
                      const std::optional<TimeSpan> &time) {
    if (!(type != SpecType::custom && type != SpecType::logic)) {
        CORA_FAIL(Error::not_supported, std::string("only a set specification has a points form"));
    }
    if (!(points.ndim() == 2)) {
        CORA_FAIL(Error::wrong_value, std::string("give the points as (N, n), one per row"));
    }
    if (!(times.size() <= 1 || times.size() == static_cast<std::size_t>(points.shape()[0]))) {
        CORA_FAIL(Error::special_error, std::string("the times are empty, one, or one per point"));
    }
    if (!(!time || !times.empty())) {
        CORA_FAIL(Error::special_error,
                  std::string("a timed specification requires a time interval"));
    }
    check_tol(std::nullopt);
}

/// Raises if the inputs of Specification::check are wrong.
template <class S>
void aux_check_inputs(const Tol &tol_arg, const ReachSet<S> &R,
                      const std::optional<TimeSpan> &time) {
    check_tol(tol_arg);
    if (!(!time || R.time_step > 0 || !R.time.empty())) {
        CORA_FAIL(Error::special_error,
                  std::string("the times of the reach set are unknown (time_step is 0)"));
    }
}

/// The set of a set specification as a polytope; a custom or a logic specification has none, with
/// the checks off as well (the dereference of its empty set would be undefined).
Polytope aux_polytope_of(const std::optional<sets::Set> &set) {
    if (!set) {
        CORA_FAIL(Error::not_supported, std::string("only a set specification has a points form"));
    }
    return priv_polytope_of(*set);
}

/// Raises if the time window [t0, t1] has t0 > t1.
void aux_check_window(const TimeSpan &time) {
    if (!(time.first <= time.second)) {
        CORA_FAIL(Error::wrong_value, std::string("the time window [t0, t1] needs t0 <= t1"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Checking one set --------------------------------------------------------------------------------

bool Specification::check_in(const ContSet &R, const std::optional<TimeSpan> &time,
                             double tol) const {
    // 1. a timed specification needs the time of the set
    if (time_ && !time) {
        CORA_FAIL(Error::special_error, "a timed specification requires a time interval");
    }
    // 2. outside the window of the specification, it holds
    if (time_ && !aux_overlap(*time_, *time, tol)) {
        return true;
    }
    // 3. a custom specification asks its predicate
    if (type_ == SpecType::custom) {
        return custom_(R);
    }
    // 4. logic is checked on traces
    if (type_ == SpecType::logic) {
        CORA_FAIL(Error::not_supported, "a logic specification is checked on traces");
    }
    // 5. a set specification: the set classes decide
    return aux_check_set(set_->get(), R, type_);
}

bool Specification::check(const ContSet &R) const {
    // check inputs
    InputChecks checks;

    // 1. the specification holds for the set
    return check_in(R, std::nullopt, resolve_tol(std::nullopt));
}

bool Specification::check(const ContSet &R, const TimeSpan &time) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_window(time);
    }

    // 1. the specification holds for the set over the time
    return check_in(R, time, resolve_tol(std::nullopt));
}


// Checking points and reachable sets --------------------------------------------------------------

bool Specification::check_points(const Tensor &points, const std::vector<double> &times) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type_, points, times, time_);
    }

    // 1. number of points
    const std::size_t N = static_cast<std::size_t>(points.shape()[0]);
    // 2. tolerance
    const double tol = resolve_tol(std::nullopt);
    // 3. the set as a polytope
    const Polytope P = aux_polytope_of(set_);
    // 4. the entries of the points
    const std::vector<double> data = points.data();
    // 5. a point in the window must satisfy the type of the specification
    for (std::size_t i = 0; i < N; ++i) {
        if (time_ && !aux_contains(*time_, times.size() == 1 ? times[0] : times[i], tol)) {
            continue;
        }
        if (P.contains(aux_point(points, data, i)).all() == (type_ == SpecType::unsafe_set)) {
            return false;
        }
    }
    // 6. all satisfy it
    return true;
}

template <class S>
bool Specification::check(const ReachSet<S> &R, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, R, time_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg);
    // 2. whether a set satisfies the specification
    const auto ok = [&](const ContSet &set, const std::optional<TimeSpan> &at) {
        return check_in(set, at, tol);
    };
    // 3. the sets of the steps: the time intervals if there are any
    const std::vector<S> &sets = !R.time_interval.empty() ? R.time_interval : R.time_point;
    // 4. without window, every set must satisfy it
    if (!time_) {
        return aux_all_hold(sets, ok);
    }
    // 5. with window, the steps that meet it
    return aux_window_holds(R, sets, *time_, tol, ok);
}

// The reachable sets of every representation that a system returns.
template bool Specification::check(const ReachSet<Zonotope> &, Tol) const;
template bool Specification::check(const ReachSet<PolyZonotope> &, Tol) const;
template bool Specification::check(const ReachSet<Set> &, Tol) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
