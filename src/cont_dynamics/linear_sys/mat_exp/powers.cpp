// powers - the powers of an interval matrix from a given order
//
// The initial power, then each next one the previous power times [A] from the right, every product
// the interval matrix product. A maximal order below the initial order gives the initial power
// only.
//
// Syntax:
//           std::vector<Interval> P = mat_exp::powers(A, max_order);
//           std::vector<Interval> P = mat_exp::powers(A, max_order, initial_order, initial_power);
//           std::vector<Zonotope> Q = mat_exp::powers(Z, max_order);
//           std::vector<Zonotope> Q = mat_exp::powers(Z, max_order, initial_order,
//             initial_power_Z);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           max_order - the last order
//           initial_order - the order of the initial power, at least 1; default: 1
//           initial_power - the power [A]^initial_order, an interval matrix; default: A
//           initial_power_Z - the power Z^initial_order, a matrix zonotope of the shape of Z;
//             default: Z
//
// Outputs:
//           P - P[k] is the interval matrix power of order initial_order + k, up to max_order (at
//             least the first)
//           Q - Q[k] is the matrix zonotope power of order initial_order + k, up to max_order
//
// Errors:
//           Error::wrong_value - initial_order < 1
//           Error::dimension_mismatch - A is not square or initial_power has not its size, when a
//             product is needed
//
// See also: matrix_power, expm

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
