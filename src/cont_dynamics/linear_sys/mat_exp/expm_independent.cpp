// expm_independent - the matrix exponential with independent powers, as CORA's expmInd
//
// A is square. The sum starts from order 0 with the identity; every power is the interval matrix
// product. The result also holds the powers and the remainder (see mat_exp::ExpmResult).
//
// Syntax:
//           mat_exp::ExpmResult R = mat_exp::expm_independent(A, max_order);
//           R = mat_exp::expm_independent(A, max_order, initial_order, initial_power);
//           mat_exp::ExpmResult R = mat_exp::expm_independent(A_zonotope, max_order);
//
// Inputs:
//           max_order - the order of the series
//           initial_order, initial_power - continue from [A]^initial_order, as given
//           A_zonotope - a zonotope
//
// Outputs:
//           R - enclosure: the sum of [A]^i / i! from the initial order to max_order, plus a box
//
// See also: expm, exponential_remainder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmInd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_independent are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order) {
    mat_exp::check_square_order("expm_independent", A, max_order);
}

/// Raises if the inputs of expm_independent are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, int64_t initial_order,
                      const Interval &initial_power) {
    mat_exp::check_continued_input("expm_independent", A, max_order, initial_order, initial_power);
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
