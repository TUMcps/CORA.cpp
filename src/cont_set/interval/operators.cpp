// operators - the operators of Interval
//
// See also: interval

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// The shift and the scaling keep the shape and the empty members.
Interval operator+(const Interval &I, const Tensor &v) { return I.with(I.inf_ + v, I.sup_ + v); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator+(const Interval &I, double s) { return I.with(I.inf_ + s, I.sup_ + s); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator*(double s, const Interval &I) {
    return s >= 0 ? I.with(I.inf_ * s, I.sup_ * s) : I.with(I.sup_ * s, I.inf_ * s);
}


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// Operators as in CORA: add, translate, scale, map (M * I) and multiply interval matrices (matmul).
Interval operator+(const Interval &I, const Interval &I2) { return I.plus(I2); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator+(const Tensor &v, const Interval &I) { return I + v; }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator+(double s, const Interval &I) { return I + s; }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(const Interval &I, const Interval &I2) { return I.minus(I2); }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(const Interval &I, const Tensor &v) { return I.minus(v); }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(const Interval &I, double s) { return I + -s; }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(double s, const Interval &I) { return I.uminus() + s; }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(const Tensor &v, const Interval &I) { return Interval::minus(v, I); }


// ========================================  operator/  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator/(const Interval &I, double d) { return I.divide(d); }


// =======================================  operator<=  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

bool operator<=(const Interval &I, const Interval &I2) { return I.less_equal(I2); }


// ========================================  operator<  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

bool operator<(const Interval &I, const Interval &I2) { return I.less(I2); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator*(const Interval &I, double s) { return s * I; }


// ========================================  operator-  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator-(const Interval &I) { return I.uminus(); }


// ========================================  operator+  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator+(const Interval &I) { return I.uplus(); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator*(const Tensor &M, const Interval &I) { return I.linear_map(M); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator*(const Interval &I, const Tensor &M) { return I.matmul(M); }


// ========================================  operator*  ======================================= //
// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

Interval operator*(const Interval &I, const Interval &I2) { return I.matmul(I2); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
