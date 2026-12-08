// expm_independent - the matrix exponential of a matrix zonotope with independent powers
//
// The sum of A^i / i! for i = 0 to max_order (each power the product of the previous with A) plus
// the remainder box of the interval matrix around A.
//
// Syntax:
//           Zonotope E = mat_exp::expm_independent(A, max_order);
//           Zonotope E = mat_exp::expm_independent(A, max_order, initial_order, initial_power);
//           Zonotope E = mat_exp::expm_independent(A_zonotope, max_order);
//
// Inputs:
//           max_order - the order of the series, nonnegative;  A is square
//           A - a box (an interval)
//           initial_order - an integer
//           initial_power - a box (an interval)
//           A_zonotope - a zonotope
//
// Outputs:
//           E - an enclosure of exp(M) for every matrix M of A, as a matrix zonotope
//
// See also: expm, expm_mixed, mat_exp::exponential_remainder

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmInd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_check_expm.h"
#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cont_dynamics/linear_sys/mat_exp/private/priv_from_interval_matrix.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope mat_exp::expm_independent(const Zonotope &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_expm(A, max_order, "expm_independent");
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
