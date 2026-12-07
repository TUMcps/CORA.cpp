// powers - the powers of a square matrix zonotope from an initial one, as CORA's powers
//
// The initial_power, then every next one the previous times A from the right (just initial_power
// if max_order is below the initial order, as CORA's cell).
//
// Syntax:
//           std::vector<Zonotope> P = mat_exp::powers(A, max_order);
//           P = mat_exp::powers(A, max_order, initial_order, initial_power);
//           std::vector<Zonotope> P = mat_exp::powers(A_zonotope, max_order);
//           std::vector<Zonotope> P = mat_exp::powers(A_zonotope, max_order, initial_order,
//             initial_power);
//
// Inputs:
//           max_order - the last order
//           initial_order - the order of initial_power (at least 1);
//           initial_power - a matrix zonotope of A's shape (default: A, with initial_order 1)
//           A_zonotope - a zonotope
//
// Outputs:
//           P - P[k] is the power of order initial_order + k, up to max_order
//
// See also: matrix_power, matmul

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/powers.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/zonotope/zonotope.h"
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
void aux_check_inputs(const Zonotope &A) {
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "powers: the matrix zonotope must be square, got the shape " +
                      shape_text(A.center().shape()));
    }
}

/// Raises if the inputs of powers are wrong.
void aux_check_inputs(const Zonotope &A, const Zonotope &initial_power, int64_t initial_order) {
    if (!(A.center().size(-2) == A.center().size(-1) &&
          initial_power.center().size(-2) == A.center().size(-2) &&
          initial_power.center().size(-1) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "powers: the matrix zonotope and the initial power must be square of one "
                  "size, got " +
                      shape_text(A.center().shape()) + " and " +
                      shape_text(initial_power.center().shape()));
    }
    if (!(initial_order >= 1)) {
        CORA_FAIL(Error::wrong_value, "powers: the initial order must be at least 1, got " +
                                          std::to_string(initial_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Zonotope> mat_exp::powers(const Zonotope &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. the powers from the first
    return powers(A, max_order, 1, A);
}

// the form with an initial power checks that it is a square set of the same size
std::vector<Zonotope> mat_exp::powers(const Zonotope &A, int64_t max_order, int64_t initial_order,
                                      const Zonotope &initial_power) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, initial_power, initial_order);
    }

    // 1. the initial power
    std::vector<Zonotope> result{initial_power};
    // 2. each power from the previous one
    for (int64_t order = initial_order + 1; order <= max_order; ++order) {
        result.push_back(result.back().matmul(A));
    }
    // 3. the powers
    return result;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
