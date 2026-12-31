// operators - the arithmetic and comparison operators of an interval, forwarding to its operations
//
// See also: interval

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdlib>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// The shift and the scaling keep the shape and the empty members.
Interval operator+(const Interval &I, const Tensor &v) {
    const Tensor p = I.broadcast_operand(v); // a point with the axes of the elements
    return I.with(I.inf_ + p, I.sup_ + p);
}


// ========================================  operator+  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The sum of an interval and a number.
Interval operator+(const Interval &I, double s) { return I.with(I.inf_ + s, I.sup_ + s); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The interval scaled by the number s.
Interval operator*(double s, const Interval &I) {
    return s >= 0 ? I.with(I.inf_ * s, I.sup_ * s) : I.with(I.sup_ * s, I.inf_ * s);
}


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// Operators: add, translate, scale, map (M * I) and multiply interval matrices (matmul).
Interval operator+(const Interval &I, const Interval &I2) { return I.plus(I2); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The sum of a point and an interval.
Interval operator+(const Tensor &v, const Interval &I) { return I + v; }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The sum of a number and an interval.
Interval operator+(double s, const Interval &I) { return I + s; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The difference of two intervals.
Interval operator-(const Interval &I, const Interval &I2) { return I.minus(I2); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The difference of an interval and a point.
Interval operator-(const Interval &I, const Tensor &v) { return I.minus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The difference of an interval and a number.
Interval operator-(const Interval &I, double s) { return I + -s; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The difference of a number and an interval.
Interval operator-(double s, const Interval &I) { return I.uminus() + s; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The difference of a point and an interval.
Interval operator-(const Tensor &v, const Interval &I) { return Interval::minus(v, I); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The interval divided by a number.
Interval operator/(const Interval &I, double d) { return I.divide(d); }


// =======================================  operator<=  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// Whether the interval I lies in the interval I2.
bool operator<=(const Interval &I, const Interval &I2) { return I.less_equal(I2); }


// ========================================  operator<  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// Whether the interval I lies in the interior of the interval I2.
bool operator<(const Interval &I, const Interval &I2) { return I.less(I2); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The interval scaled by the number s, from the right.
Interval operator*(const Interval &I, double s) { return s * I; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The negated interval.
Interval operator-(const Interval &I) { return I.uminus(); }


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The interval itself.
Interval operator+(const Interval &I) { return I.uplus(); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The product of a matrix and an interval.
Interval operator*(const Tensor &M, const Interval &I) { return I.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The product of an interval and a matrix.
Interval operator*(const Interval &I, const Tensor &M) { return I.matmul(M); }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The product of two intervals.
Interval operator*(const Interval &I, const Interval &I2) { return I.matmul(I2); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
