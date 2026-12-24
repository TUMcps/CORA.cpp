// operators - the operators of ranges
//
// The bounds are tensors of one shape: the sum adds them, the difference subtracts crosswise, the
// product takes the least and the greatest of the four products of the ends, and the product with a
// number scales the bounds, swapped if the number is negative.
//
// Syntax:
//           R = a + b;
//           R = a - b;
//           R = a * b;
//           R = a * s;
//
// Inputs:
//           a - a range (...)
//           b - a range of the shape of a
//           s - the factor of a range
//
// Outputs:
//           R - the range (...) of the result
//
// See also: square, enclose, plus

// CORA.cpp only: the arithmetic of the class Range
// CORA.cpp: coracpp/expr/range_arithmetic

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   24-December-2026
// Reviewed:      ---

/// The sum of two ranges.
Range operator+(const Range &a, const Range &b) { return {a.lo + b.lo, a.hi + b.hi}; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The difference of two ranges.
Range operator-(const Range &a, const Range &b) { return {a.lo - b.hi, a.hi - b.lo}; }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The product of two ranges.
Range operator*(const Range &a, const Range &b) {
    const Tensor p[4] = {a.lo.multiply(b.lo), a.lo.multiply(b.hi), a.hi.multiply(b.lo),
                         a.hi.multiply(b.hi)};
    return {p[0].minimum(p[1]).minimum(p[2].minimum(p[3])),
            p[0].maximum(p[1]).maximum(p[2].maximum(p[3]))};
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The range scaled by a number.
Range operator*(const Range &a, double s) {
    return s >= 0 ? Range(a.lo * s, a.hi * s) : Range(a.hi * s, a.lo * s);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
