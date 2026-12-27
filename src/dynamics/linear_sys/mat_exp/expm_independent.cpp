// expm_independent - the exponential of an interval matrix with independent powers
//
//           exp(M) in I + sum_{i=1}^{max_order} [A]^i / i! + [-W, W]   for every M in [A]
//
// Every power is the interval matrix product of the previous power with [A]; the dependency between
// the factors is not kept. W is the remainder of exponential_remainder. With initial_order and
// initial_power the series is continued from initial_power = [A]^initial_order: its terms from that
// order on, with the remainder. Raises Error::dimension_mismatch if A or initial_power is not
// square, or they differ in size; Error::wrong_value if an order is negative.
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
// See also: expm, exponential_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmInd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/mat_exp/private/priv_expm_series.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_independent are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order) {
    mat_exp::check_square_order(A, max_order);
}

/// Raises if the inputs of expm_independent are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, int64_t initial_order,
                      const Interval &initial_power) {
    mat_exp::check_continued_input(A, max_order, initial_order, initial_power);
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmResult mat_exp::expm_independent(const Interval &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order);
    }

    // 1. CORA starts the powers at [A]^1 = A and the sum at the identity [A]^0
    return priv_expm_series(A, priv_identity(A), 1, A, 1, max_order);
}

mat_exp::ExpmResult mat_exp::expm_independent(const Interval &A, int64_t max_order,
                                              int64_t initial_order,
                                              const Interval &initial_power) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, initial_order, initial_power);
    }

    // 1. the series continued from the given power
    return priv_expm_continued(A, max_order, initial_order, initial_power);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
