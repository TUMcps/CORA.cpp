// priv_power - an integer power of a tensor
//
// Syntax:
//           Tensor p = priv_power(a, n);
//
// Inputs:
//           a - the base (...)
//           n - the integer exponent; a negative one gives the reciprocal
//
// Outputs:
//           p - a^n elementwise (...)
//
// See also: priv_power.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/evalPoint

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_power.h"
#include "cora/global/tensor/tensor.h"

#include "global/expr/private/priv_constant.h"

#include <cmath>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// a^n for n > 0, by repeated squaring: the product of a^(2^j) over the set bits j of n.
Tensor aux_square_and_multiply(const Tensor &a, int n) {
    Tensor result, base = a;
    for (int k = n; k > 0; k >>= 1) {
        if (k & 1) {
            result = result.defined() ? result.multiply(base) : base;
        }
        if (k > 1) {
            base = base.multiply(base);
        }
    }
    return result;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// a^n for a tensor and an integer n, by repeated squaring.
Tensor priv_power(const Tensor &a, int n) {
    // 1. a negative power is the reciprocal of the positive one
    if (n < 0) {
        return priv_constant(a, 1.0).divide(priv_power(a, -n));
    }
    // 2. the zeroth power is 1
    if (n == 0) {
        return priv_constant(a, 1.0);
    }
    // 3. the product of the squares a^(2^j) for the bits j of n that are set
    return aux_square_and_multiply(a, n);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
