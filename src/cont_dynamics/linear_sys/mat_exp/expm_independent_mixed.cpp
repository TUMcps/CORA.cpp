// expm_independent_mixed - the matrix exponential with independent powers in two parts, as CORA's
//
// A is square. The rest has its remainder box as in expm_independent. The result also holds the
// powers of both parts and the remainder (see mat_exp::ExpmMixedResult).
//
// Syntax:
//           mat_exp::ExpmMixedResult R = mat_exp::expm_independent_mixed(A, intermediate_order,
//             max_order);
//           mat_exp::ExpmMixedResult R = mat_exp::expm_independent_mixed(A_zonotope,
//             intermediate_order, max_order);
//
// Inputs:
//           intermediate_order >= 1, max_order >= 0 - the orders of the two parts
//           A_zonotope - a zonotope
//
// Outputs:
//           R - enclosure: the sum of [A]^i / i! from the identity to intermediate_order
//           enclosure_rest - the series continued from [A] [A]^intermediate_order, with a remainder
//
// See also: expm_independent, expm_mixed, powers

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_independent_mixed are wrong.
void aux_check_inputs(const Interval &A, int64_t intermediate_order, int64_t max_order) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_independent_mixed: the matrix must be square, got the shape " +
                      shape_text(A.inf().shape()));
    }
    if (!(intermediate_order >= 1 && max_order >= 0)) {
        CORA_FAIL(
            Error::wrong_value,
            std::string("expm_independent_mixed: needs intermediate_order >= 1, max_order >= 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmMixedResult
mat_exp::expm_independent_mixed(const Interval &A, int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, intermediate_order, max_order);
    }

    // 1. the powers up to the intermediate order
    std::vector<Interval> pow = powers(A, intermediate_order);
    // 2. the sum up to the intermediate order
    Interval first = priv_identity(A);
    // 3. the terms of the sum
    for (int64_t i = 1; i <= intermediate_order; ++i) {
        first = priv_sum(first, pow[i - 1] * (1.0 / priv_factorial(i)));
    }
    // 4. the series continued from the next power
    const mat_exp::ExpmResult rest = expm_independent(A, max_order, intermediate_order + 1,
                                                      A.matmul(pow[intermediate_order - 1]));
    // 5. the first part, the rest and the powers
    return {first, rest.enclosure, std::move(pow), rest.powers, rest.remainder};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
