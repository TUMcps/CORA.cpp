// powers - the powers of an interval matrix from a given order, as CORA's intervalMatrix.powers
//
// The initial power, then each one the previous times A, from the right (CORA's pow{i} = pow{i-1}
// * A; matrix_power multiplies from the left), every product the interval matrix product.
//
// Syntax:
//           std::vector<Interval> P = mat_exp::powers(A, N);
//           P = mat_exp::powers(A, N, initial_order, initial_power);
//           std::vector<Interval> P = mat_exp::powers(A_zonotope, max_order);
//           std::vector<Interval> P = mat_exp::powers(A_zonotope, max_order, initial_order,
//             initial_power);
//
// Inputs:
//           N - the last order
//           initial_order >= 1, initial_power - the power of that order (default: 1 and A)
//           A_zonotope - a zonotope
//           max_order - an integer
//
// Outputs:
//           P - P[k] is the power of order initial_order + k, up to N (at least the first)
//
// See also: matrix_power, matmul, expm

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/powers.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of powers are wrong.
void aux_check_inputs(int64_t initial_order, int64_t max_order, const Interval &A,
                      const Interval &initial_power) {
    if (!(initial_order >= 1)) {
        CORA_FAIL(Error::wrong_value, "powers: the initial order must be at least 1, got " +
                                          std::to_string(initial_order));
    }
    if (!(max_order <= initial_order || (A.inf().size(-2) == A.inf().size(-1) &&
                                         initial_power.inf().size(-1) == A.inf().size(-2)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "powers: A must be square and the initial power must have " +
                      std::to_string(A.inf().size(-2)) + " columns, got " +
                      shape_text(A.inf().shape()) + " and " +
                      shape_text(initial_power.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// a forwarding body: the three-argument form is the checking entry
std::vector<Interval> mat_exp::powers(const Interval &A, int64_t m) { return powers(A, m, 1, A); }

std::vector<Interval> mat_exp::powers(const Interval &A, int64_t max_order, int64_t initial_order,
                                      const Interval &initial_power) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(initial_order, max_order, A, initial_power);
    }

    // 1. the first power
    std::vector<Interval> pow{initial_power};
    // 2. the following powers, each from the previous
    for (int64_t order = initial_order + 1; order <= max_order; ++order) {
        pow.push_back(pow.back().matmul(A));
    }
    // 3. the powers
    return pow;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
