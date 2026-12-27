// expm_independent - the matrix exponential of a matrix zonotope with independent powers
//
//           exp(M) in sum_{i=0}^{max_order} A^i / i! + [-W, W]   for every M in A
//
// Each power is the product of the previous power with A (Zonotope::matmul); W is the remainder box
// of exponential_remainder of the interval matrix around A. The sum starts with the identity.
// Raises Error::dimension_mismatch if A is not square, Error::wrong_value if max_order is negative.
//
// Syntax:
//           mat_exp::ExpmResult R = mat_exp::expm_independent(A, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm_independent(A, max_order, initial_order,
//             initial_power);
//           Zonotope E = mat_exp::expm_independent(Z, max_order);
//           Polytope E = mat_exp::expm_independent(P, max_order);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           max_order - the order of the series, nonnegative
//           initial_order - the order of initial_power, nonnegative
//           initial_power - the power [A]^initial_order, an interval matrix (..., n, n)
//           P - a square matrix polytope, for its form (mat_exp/polytope)
//
// Outputs:
//           R - the result for an interval matrix as for expm: enclosure, powers, first_order and
//             remainder
//           E - the enclosure of exp(M) for every matrix M of Z, a matrix zonotope
//
// See also: expm, expm_mixed, mat_exp::exponential_remainder

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmInd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_check_expm.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/mat_exp/private/priv_from_interval_matrix.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope mat_exp::expm_independent(const Zonotope &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_expm(A, max_order);
    }

    // 1. the sum and the power, from the identity
    Zonotope sum = matrix_power(A, 0), power = matrix_power(A, 0);
    // 2. the terms of the series
    for (int64_t i = 1; i <= max_order; ++i) {
        power = power * A;
        sum = sum + power * (1.0 / priv_factorial(i));
    }
    // 3. the remainder of the series
    const Interval remainder = mat_exp::exponential_remainder(A.interval(), max_order);
    // 4. the sum with the remainder
    return sum + priv_from_interval_matrix(remainder);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
