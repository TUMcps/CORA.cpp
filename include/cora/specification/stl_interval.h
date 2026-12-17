// stl_interval - a time interval with open or closed ends
//
//           I = {t | lb <= t <= ub}, the ends included where closed
//
// The times a signal temporal logic operator looks at: a subset of the non-negative reals with each
// end open or closed, or empty. A NaN bound or a lower bound below 0 is
// Error::wrong_input_in_constructor. The bounds are doubles; the operations keep the lower bound at
// least 0 (they clamp it or refuse a result below 0).
//
// Syntax:
//           StlInterval I;
//           StlInterval I(x);
//           StlInterval I(lb, ub);
//           StlInterval I(lb, ub, closed);
//           StlInterval I(lb, ub, lc, rc);
//           StlInterval I(J);
//           StlInterval I = StlInterval::empty();
//           StlInterval I = StlInterval::empty(n);
//
// Inputs:
//           x - the time of a point interval [x, x], non-negative
//           lb - the lower bound, non-negative, not NaN
//           ub - the upper bound, not NaN; it may be infinite
//           closed - whether both ends are closed (default: true)
//           lc - whether the lower end is closed
//           rc - whether the upper end is closed; an infinite upper end is open whatever rc says
//           n - the dimension, which is 1 (Error::wrong_value otherwise)
//           J - a single interval of dimension 1 (Error::wrong_value otherwise)
//
// Outputs:
//           I - the interval; the empty one for no argument, for lb > ub, for lb == ub with an open
//             end and for an infinite lb
//
// See also: specification/specification.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/stlInterval.m
// CORA: specification/@stlInterval/dim.m
// CORA: specification/@stlInterval/isemptyobject.m
// CORALean: Specification/STLInterval/STLInterval.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

namespace cora::specification {

/// A bound of an interval and whether it belongs to it.
struct StlEndpoint {
    /// The end of the interval.
    double value;
    /// Whether the end is closed.
    bool closed;
};

/// A time interval of open or closed ends.
class StlInterval {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The empty interval.
    StlInterval() = default;

    /// The point [x, x].
    explicit StlInterval(double x) : StlInterval(x, x, true, true) {}

    /// [lb, ub], both ends closed unless `closed` is false.
    StlInterval(double lb, double ub, bool closed = true) : StlInterval(lb, ub, closed, closed) {}

    /// The interval from lb to ub with the ends closed as lc and rc say;
    /// Error::wrong_input_in_constructor for lb < 0 or a NaN bound.
    StlInterval(double lb, double ub, bool lc, bool rc);

    /// The closed interval of a one-dimensional interval J; Error::wrong_value if it is not one.
    explicit StlInterval(const sets::Interval &J);

    /// The empty interval; only n = 1 (STL intervals are one-dimensional, Error::wrong_value).
    static StlInterval empty(int64_t n = 1);


    // Queries -------------------------------------------------------------------------------------

    /// Whether it is the empty interval.
    bool is_empty_object() const noexcept { return empty_; }

    /// The lower bound (0 for the empty interval); the upper one may be infinite.
    double lower() const noexcept { return lower_; }

    /// The upper end of the interval.
    double upper() const noexcept { return upper_; }

    /// Whether the lower end is closed.
    bool left_closed() const noexcept { return lc_; }

    /// Whether the upper end is closed.
    bool right_closed() const noexcept { return rc_; }

    /// Always 1.
    int64_t dim() const noexcept { return 1; }

    /// The lower bound and whether it is attained; the empty interval gives (NaN, true).
    StlEndpoint infimum() const;

    /// The upper bound and whether it is attained; the empty interval gives (NaN, true).
    StlEndpoint supremum() const;

    /// The closed one-dimensional Interval [lower, upper] of the bounds (ends ignored).
    sets::Interval interval() const;


    // Operations ----------------------------------------------------------------------------------

    /// The intersection of two intervals.
    StlInterval and_(const StlInterval &other) const;

    /// The sum of the times: {s + t}; empty if either is.
    StlInterval plus(const StlInterval &other) const;

    /// Every time moved by the number c (the lower bound must stay non-negative, else
    /// Error::wrong_input_in_constructor).
    StlInterval plus(double c) const;

    /// The bounds moved by the infimum and supremum of the one-dimensional Interval J.
    StlInterval plus(const sets::Interval &J) const;

    /// The differences {s - t} of the times, the lower bound clamped to 0 (closed there).
    StlInterval minus(const StlInterval &other) const;

    /// The times moved down by c, the lower bound clamped to 0.
    StlInterval minus(double c) const;

    /// The times moved down by the one-dimensional Interval J, the lower bound clamped to 0.
    StlInterval minus(const sets::Interval &J) const;

    /// The Minkowski difference {t | t + sub subset of this}; type "exact" or "inner" (the same
    /// result); unbounded this and sub give an unbounded result (docs/cora-differences.md).
    StlInterval minkowski_difference(const StlInterval &sub,
                                     const std::string &type = "exact") const;

    /// The interval with its lower end closed (unchanged if empty).
    StlInterval left_closure() const;

    /// The interval with its upper end closed (unchanged if empty or unbounded).
    StlInterval right_closure() const;

    /// [0, lower] with the end open where this is closed; Error::empty_set if empty.
    StlInterval to_left() const;

    /// [upper, inf) with the end open where this is closed; Error::empty_set if empty.
    StlInterval to_right() const;


    // Comparison ----------------------------------------------------------------------------------

    /// Whether the number t lies in it, the bounds compared up to tol.
    bool contains(double t, Tol tol = std::nullopt) const;

    /// Whether the interval S lies in it, the bounds compared up to tol.
    bool contains(const StlInterval &S, Tol tol = std::nullopt) const;

    /// Bounds equal up to tol and the same open and closed ends; two empty ones are equal.
    bool isequal(const StlInterval &other, Tol tol = std::nullopt) const;

    /// Whether it is a set of that type: "emptySet", "stlInterval", "point" (a closed interval of
    /// radius within tol of zero) or "origin" (a closed interval of both bounds within tol of 0);
    /// other types are Error::not_supported.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// Whether two intervals are equal.
    bool operator==(const StlInterval &other) const { return isequal(other); }

    /// Whether two intervals differ.
    bool operator!=(const StlInterval &other) const { return !isequal(other); }

    /// "[0, 2)", or "{}" for the empty interval.
    std::string to_string() const;

  private:
    double lower_ = 0, upper_ = 0;
    bool lc_ = false, rc_ = false, empty_ = true;
};

/// Prints an interval.
std::ostream &operator<<(std::ostream &os, const StlInterval &I);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
