// specification - a requirement on reachable sets: a set, a predicate or a formula
//
// A safe set S and an invariant S must contain the reachable sets (S contains R); an unsafe set S
// must not touch them (S and R do not intersect). Both are decided without a tolerance. S is a set
// of any class, typically a Polytope {x | A x <= b}; the check asks the set's own operations
// (cora::sets::contains and cora::sets::is_intersecting), so a pair of classes without one is
// Error::noops. A custom specification is a predicate on the set; a logic one holds a formula of
// signal temporal logic (Stl) and is checked on traces. It may be active in a time window and in
// some locations (0-based); outside its window it holds. A list of specifications (a std::vector)
// holds when each one does. A batch of sets is not supported.
//
// Syntax:
//           Specification spec = Specification::safe_set(S);
//           Specification spec = Specification::unsafe_set(S);
//           Specification spec = Specification::invariant(S);
//           Specification spec = Specification::custom(holds);
//           Specification spec = Specification::logic(formula);
//           Specification timed = spec.with_time(t0, t1);
//           Specification placed = spec.with_locations(locations);
//           bool ok = spec.check(R);
//           bool ok = spec.check(R, {t0, t1});
//           bool ok = spec.check(reach_set);
//           bool ok = spec.check(reach_set, tol);
//           bool ok = spec.check(sets);
//           int k = spec.first_violation(sets);
//           bool ok = spec.check_points(points);
//           bool ok = spec.check_points(points, times);
//           Specification part = spec.project(dims);
//           bool same = spec.isequal(other);
//           bool same = spec.isequal(other, tol);
//
// Inputs:
//           S - the set of the specification, of any class
//           holds - a predicate on a set, true where the specification holds
//           formula - a formula of signal temporal logic (Stl)
//           t0 - start of a time window, finite
//           t1 - end of the window, finite, t0 <= t1
//           locations - the locations (0-based, nonnegative) of a hybrid automaton in which it is
//             active
//           spec - a specification
//           R - the set to check, of the dimension of the set of the specification; with {t0, t1}
//             the times it exists over
//           reach_set - a ReachSet: its time_interval sets, else its time_point sets, each against
//             the window
//           sets - a sequence of sets, such as ReachSet::time_interval
//           tol - tolerance of the time comparisons, nonnegative; default: the repository tolerance
//           points - the points (N, n), one per row
//           times - the time of each point: none, one for all, or one per point (N)
//           dims - the dimensions to keep, 0-based
//           other - a second specification
//
// Outputs:
//           spec - the specification
//           timed - the specification active in [t0, t1]
//           placed - the specification active in the locations
//           ok - whether the sets (every set of the sequence, every point) satisfy the
//             specification
//           k - the index of the first set of the sequence that violates it, or -1
//           part - the specification on the projected set
//           same - whether the two have the same type, window, locations and set up to tol
//
// See also: cora/sets/registry.h, cora/sets/polytope/polytope.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/specification.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/specification/stl.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

/// The kind of specification.
enum class SpecType {
    /// The reachable sets must stay in the set.
    safe_set,
    /// The reachable sets must stay out of the set.
    unsafe_set,
    /// The reachable sets must stay in the invariant.
    invariant,
    /// A user-defined specification.
    custom,
    /// A logic formula over the reachable sets.
    logic,
};

/// The closed time interval [t0, t1] in which a specification is active.
using TimeSpan = std::pair<double, double>;

/// A specification on reachable sets: a set and the kind of check.
class Specification {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The reachable sets must lie in the set S.
    static Specification safe_set(const sets::Set &S);

    /// The reachable sets must not touch the set S.
    static Specification unsafe_set(const sets::Set &S);

    /// The reachable sets must stay in the set S.
    static Specification invariant(const sets::Set &S);

    /// A predicate on the set: it holds where `holds` returns true. It has no set.
    static Specification custom(std::function<bool(const sets::ContSet &)> holds);

    /// A temporal logic formula that the traces must satisfy. It has no set and no check on sets;
    /// the formula's own operations decide it.
    static Specification logic(const Stl &formula);


    // Queries -------------------------------------------------------------------------------------

    /// The kind of the specification.
    SpecType type() const { return type_; }

    /// The formula of a logic specification; Error::wrong_value for another type.
    const Stl &formula() const;

    /// The same specification, active in [t0, t1].
    Specification with_time(double t0, double t1) const;

    /// The same specification, active in these locations of a hybrid automaton (0-based).
    Specification with_locations(std::vector<int64_t> locations) const;

    /// The time window in which it is active; none: the whole horizon.
    const std::optional<TimeSpan> &time() const { return time_; }

    /// The locations in which it is active; empty: everywhere.
    const std::vector<int64_t> &locations() const { return locations_; }


    // Checking ------------------------------------------------------------------------------------

    /// The set of a safe or unsafe specification; Error::wrong_value for a custom one.
    const sets::Set &set() const;

    /// Whether the set R satisfies the specification.
    bool check(const sets::ContSet &R) const;

    /// Whether the set R, which exists over the times `time`, satisfies the specification: one
    /// that is active in another window is satisfied. A timed specification needs the time.
    bool check(const sets::ContSet &R, const TimeSpan &time) const;

    /// Whether the points (N, n), one per row, satisfy it; `times` (empty, one, or N) are their
    /// times, which a timed specification needs. A custom one is Error::not_supported.
    bool check_points(const Tensor &points, const std::vector<double> &times = {}) const;

    /// Whether the reachable sets satisfy it: each step's time_interval set (the time_point sets
    /// where the window is one instant), against the window; no step in the window violates it.
    /// Tolerance of the time comparisons: tol.
    template <class S>
    bool check(const dynamics::ReachSet<S> &R, Tol tol = std::nullopt) const;

    /// Whether every point of every trajectory (its states x) satisfies it; one that is active in a
    /// window without a point is violated, since nothing is known there.
    bool check(const dynamics::Trajectory &trajectory) const;

    /// Whether every set of a sequence (such as ReachSet::time_interval) does.
    template <class S>
    bool check(const std::vector<S> &sets) const {
        return first_violation(sets) < 0;
    }

    /// The index of the first set that violates the specification, or -1.
    template <class S>
    int first_violation(const std::vector<S> &sets) const {
        for (std::size_t k = 0; k < sets.size(); ++k) {
            if (!check(sets[k])) {
                return static_cast<int>(k);
            }
        }
        return -1;
    }

    /// The projection of the set onto the dimensions `dims` (0-based); custom: not_supported.
    Specification project(const std::vector<int64_t> &dims) const;

    /// Same type, window, locations and set up to tol; a custom predicate cannot be compared
    /// (Error::not_supported).
    bool isequal(const Specification &other, Tol tol = std::nullopt) const;


    // Display -------------------------------------------------------------------------------------

    /// The block that operator<< prints: the type, the set or formula, the window, the locations.
    std::string display() const;

    /// The specification as data, for display, JSON and code.
    Record record() const;

  private:
    Specification(SpecType type, std::optional<sets::Set> set,
                  std::function<bool(const sets::ContSet &)> custom = nullptr)
        : type_(type), set_(std::move(set)), custom_(std::move(custom)) {}
    Specification(SpecType type, Stl formula) : type_(type), formula_(std::move(formula)) {}

    /// check(R) on a set over `time` (none: untimed).
    bool check_in(const sets::ContSet &R, const std::optional<TimeSpan> &time, double tol) const;

    SpecType type_;
    std::optional<sets::Set> set_;
    std::optional<TimeSpan> time_;
    std::vector<int64_t> locations_;
    std::function<bool(const sets::ContSet &)> custom_;
    std::optional<Stl> formula_;
};

/// Prints the block of the specification (display), plain off a terminal.
inline std::ostream &operator<<(std::ostream &out, const Specification &spec) {
    write_display(out, spec.record());
    return out;
}


// Lists of specifications -------------------------------------------------------------------------

/// The specifications of both lists in one.
std::vector<Specification> add(const std::vector<Specification> &specs1,
                               const std::vector<Specification> &specs2);

/// Whether the list holds no specification.
bool is_empty(const std::vector<Specification> &specs);

/// Whether both lists hold the same specifications in any order.
bool isequal(const std::vector<Specification> &specs1, const std::vector<Specification> &specs2,
             Tol tol = std::nullopt);

/// The specifications of a list apart: those that are no temporal logic, and those that are, each
/// in the order of the list.
std::pair<std::vector<Specification>, std::vector<Specification>>
split_logic(const std::vector<Specification> &specs);

/// Where a list of specifications is violated first (first_violation).
struct Violation {
    /// The index of the specification in the list.
    int64_t specification = 0;
    /// The step of the reachable set or the time point of the trajectory; the row of points; -1 if
    /// the window of the specification holds nothing to check, and for a single set.
    int64_t step = -1;
    /// The trajectory, and its realization; -1 for sets and points.
    int64_t trajectory = -1, sample = -1;
};

/// The first specification that the set R, which exists over `time` (none: untimed), violates.
std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const sets::ContSet &R,
                                         const std::optional<TimeSpan> &time = std::nullopt);

/// The first specification that a point (N, n) violates, and that point.
std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const Tensor &points,
                                         const std::vector<double> &times = {});

/// The first specification that a trajectory violates, and the first such point of its states.
std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const dynamics::Trajectory &trajectory);

/// The first specification that a reachable set violates, and the first such step.
template <class S>
std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const dynamics::ReachSet<S> &R);

/// The specifications with the sets projected onto `dims`.
std::vector<Specification> project(const std::vector<Specification> &specs,
                                   const std::vector<int64_t> &dims);

/// The inverse of untimed specifications of one type: safe sets become the unsafe set of their
/// intersection; one unsafe set becomes a safe set; several unsafe sets
/// become the unsafe sets that cover the complement of their union.
std::vector<Specification> inverse(const std::vector<Specification> &specs);

/// The robustness of each point (N, n), one per row, of an untimed specification: the distance
/// inside (positive) or outside (negative) a safe set or invariant, reversed for an unsafe set. A
/// timed specification needs the times: the next overload.
Tensor robustness(const Specification &spec, const Tensor &points);

/// The robustness of a trajectory: the least over the points in the specification's window (Inf
/// if none), the trajectory interpolated at the window's center if no point is in it.
double robustness(const Specification &spec, const Tensor &points,
                  const std::vector<double> &times);

/// The least robustness over the trajectories: of the outputs y, or of the states x without
/// outputs.
double robustness(const std::vector<Specification> &specs, const dynamics::Trajectory &trajectory);

/// The least robustness over a list of specifications, per point or over the trajectory.
Tensor robustness(const std::vector<Specification> &specs, const Tensor &points);

/// The robustness of a list of specifications at the points.
double robustness(const std::vector<Specification> &specs, const Tensor &points,
                  const std::vector<double> &times);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
