// expm_mixed - the matrix exponential in two parts, as CORA's expmMixed
//
// r is the step and k the intermediate order. The rest is continued as expm does. The result also
// holds the powers of both parts and the remainder.
//
// Syntax:
//           mat_exp::ExpmMixedResult R = mat_exp::expm_mixed(A, r, intermediate_order, max_order);
//           mat_exp::ExpmMixedResult R = mat_exp::expm_mixed(A_zonotope, r, intermediate_order,
//             max_order);
//
// Inputs:
//           r - the step, nonzero
//           intermediate_order - where the first part ends, at least 2;
//           max_order - the order of the series;  A is square
//           A_zonotope - a zonotope
//
// Outputs:
//           R - enclosure: I + [A] + [A]^2 / 2 with dependent terms at step r, plus terms to k
//           enclosure_rest - the series from the order k + 1 to max_order with the remainder
//
// See also: expm, dependent_terms

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmMixed.m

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

/// Raises if the inputs of expm_mixed are wrong.
void aux_check_inputs(const Interval &A, double r, int64_t intermediate_order) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_mixed: the matrix must be square, got the shape " +
                      shape_text(A.inf().shape()));
    }
    if (!(r != 0)) {
        CORA_FAIL(Error::wrong_value, std::string("expm_mixed: the step must not be 0"));
    }
    if (!(intermediate_order >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("expm_mixed: the intermediate order is too low, give at least 2"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmMixedResult mat_exp::expm_mixed(const Interval &A, double r,
                                             int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, r, intermediate_order);
    }

    // 1. the second order terms
    const auto [square, H] = dependent_terms(A * (1.0 / r), r);
    // 2. the powers so far
    std::vector<Interval> powers{A, square};
    // 3. the sum of the terms so far
    Interval first = H;
    // 4. the sum up to the intermediate order
    for (int64_t order = 3; order <= intermediate_order; ++order) {
        powers.push_back(powers.back().matmul(A));
        first = priv_sum(first, powers.back() * (1.0 / priv_factorial(order)));
    }
    // 5. the next power
    const Interval start = A.matmul(powers[intermediate_order - 1]);
    // 6. the series continued, as the five-argument expm
    const mat_exp::ExpmResult rest = expm(A, r, max_order, intermediate_order + 1, start);
    // 7. the first part, the rest and the powers
    return {first, rest.enclosure, std::move(powers), rest.powers, rest.remainder};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
