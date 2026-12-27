// check - whether a set, a sequence of sets, a reach set or points satisfy a specification
//
// A safe set or an invariant S holds for R if S contains R; an unsafe set S if they do not
// intersect; neither up to a tolerance (aux_check_set). The classes' own operations decide through
// the binary registry; a pair without one is Error::noops. A custom specification asks its
// predicate, once for the whole set; a logic one is checked on traces only (Error::not_supported).
// A timed specification holds for a set that exists outside its window and needs the time of R
// (Error::special_error). A reach set is checked step by step; a window outside the horizon is a
// violation. The points form converts the set to a polytope. A set or point with NaN, or an
// infinite center or generator, raises Error::reach_set_explosion; infinite bounds are meant.
//
// Syntax:
//           ok = spec.check(R);
//           ok = spec.check(R, {t0, t1});
//           ok = spec.check(reach_set);
//           ok = spec.check(reach_set, tol);
//           ok = spec.check(trajectory);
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
//           trajectory - trajectories with states x of the dimension of the set: every point of
//             every run, one without a point in the window is a violation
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
// CORALean: Specification/Operations/Check.lean: a safe set and an invariant contain R

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/specification/specification.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/polytope/private/priv.h"
#include "specification/private/priv_polytope_of.h"
#include "specification/private/priv_runs.h"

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


// Steps -------------------------------------------------------------------------------------------

/// Whether R is an interval without points.
bool aux_is_empty_box(const ContSet &R) {
    return R.class_id() == ClassId::interval && static_cast<const Interval &>(R).is_empty();
}

/// An interval as the polytope of its bounds, which are its halfspaces exactly.
Polytope aux_polytope_of_box(const ContSet &S) {
    return priv_polytope_of(sets::Set(static_cast<const Interval &>(S)));
}

/// The halfspaces of a specification set that is a halfspace polytope or an interval, else none.
std::optional<sets::HostH> aux_rows_of(const ContSet &S) {
    if (S.class_id() == ClassId::interval) {
        return sets::priv_host_h(aux_polytope_of_box(S).constraints());
    }
    if (S.class_id() != ClassId::polytope || !static_cast<const Polytope &>(S).is_h_rep()) {
        return std::nullopt;
    }
    return sets::priv_host_h(static_cast<const Polytope &>(S).constraints());
}

/// Whether R is proven to share no point with the specification set S: by one row of S, else by the
/// linear program with its answer checked, whatever the backend.
bool aux_proven_apart(const ContSet &S, const ContSet &R) {
    const std::optional<sets::HostH> H = aux_rows_of(S);
    if (H && sets::priv_takes_row_bounds(R) && R.dim() == H->n && !aux_is_empty_box(R)) {
        if (sets::priv_row_separates(*H, R)) {
            return true;
        }
        // one halfspace: its row decides
        if (H->A.size() == 1 && H->Ae.empty()) {
            return false;
        }
    }
    const LinProgCheckScope checked("on");
    return !sets::detail::is_intersecting_impl(S, R, std::nullopt);
}

/// Whether R satisfies the set specification: S contains it (safe set, invariant) or is apart from
/// it (unsafe set), neither up to a tolerance.
bool aux_check_set(const ContSet &S, const ContSet &R, SpecType type) {
    const bool unsafe = type == SpecType::unsafe_set;
    const BinaryOp op = unsafe ? BinaryOp::is_intersecting : BinaryOp::contains;
    // not under the input checks: a nested entry does not check, and the operands must fit
    sets::detail::check_operands(op, S, R, std::nullopt);
    // a NaN compares false: the set would lie in any halfspace, and meet none
    sets::priv_check_finite(R);
    if (unsafe) {
        return aux_proven_apart(S, R);
    }
    // an interval is its halfspaces, which hold exactly
    if (S.class_id() == ClassId::interval) {
        return aux_polytope_of_box(S).contains(R);
    }
    // a halfspace set decides at tolerance 0 by itself; the others are told so
    return sets::detail::contains_impl(S, R, S.class_id() == ClassId::polytope ? Tol() : Tol(0.0));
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

/// Whether a point of the run lies in the window, if there is one: a window outside a run is a
/// violation, as for a reach set.
bool aux_reaches_window(const Run &run, const std::optional<TimeSpan> &window) {
    const double tol = resolve_tol(std::nullopt);
    return !window || std::any_of(run.times.begin(), run.times.end(),
                                  [&](double t) { return aux_contains(*window, t, tol); });
}

/// Whether the K sets of R reach the time t.
template <class S>
bool aux_reaches(const ReachSet<S> &R, std::size_t K, double t, double tol) {
    return K > 0 && t <= priv_step_time(R, !R.time_interval.empty() ? K : K - 1) + tol;
}

/// Whether every set satisfies the specification, ok(set, window) deciding for one.
template <class S, class F>
bool aux_all_hold(const std::vector<S> &sets, const F &ok) {
    // a reach set without a set says nothing
    if (sets.empty()) {
        return false;
    }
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
    const auto time_at = [&](std::size_t j) { return priv_step_time(R, j); };
    if (K == 0 || !aux_overlap(window, {time_at(0), time_at(intervals ? K : K - 1)}, tol)) {
        return false;
    }
    bool checked = false;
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
        checked = true;
    }
    // a window between the time points of a reach set without sets over time meets no set
    return checked;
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
    // a NaN time lies in no window, so its point would not be checked
    if (std::any_of(times.begin(), times.end(), [](double t) { return std::isnan(t); })) {
        CORA_FAIL(Error::wrong_value, std::string("a time is NaN"));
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

/// Raises if a trajectory has no states.
void aux_check_inputs(const Trajectory &trajectory) {
    if (!trajectory.x()) {
        CORA_FAIL(Error::wrong_value, "the trajectory has no states x to check");
    }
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

bool Specification::check(const Trajectory &trajectory) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectory);
    }

    // 1. the runs
    const std::vector<Run> runs = priv_runs(*trajectory.x(), trajectory.t());
    // 2. each has a point in the window, and every such point satisfies it
    return std::all_of(runs.begin(), runs.end(), [&](const Run &run) {
        return aux_reaches_window(run, time_) && check_points(run.points, run.times);
    });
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
    // 4. a run that stopped says nothing about the time after its last set
    if (!R.completed && !(time_ && aux_reaches(R, sets.size(), time_->second, tol))) {
        return false;
    }
    // 5. without window, every set must satisfy it
    if (!time_) {
        return aux_all_hold(sets, ok);
    }
    // 6. with window, the steps that meet it
    return aux_window_holds(R, sets, *time_, tol, ok);
}

// The reachable sets of every representation that a system returns.
template bool Specification::check(const ReachSet<Zonotope> &, Tol) const;
template bool Specification::check(const ReachSet<PolyZonotope> &, Tol) const;
template bool Specification::check(const ReachSet<Set> &, Tol) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
