// priv_polytope_series - the Taylor terms of the exponential of a matrix polytope
//
// The running product of the vertex matrices and the Minkowski sum of the terms; after each the
// vertices inside the hull of the others are dropped (compact "V"), which keeps the set.
//
// Syntax:
//           const auto [sum, power] = priv_polytope_series(A, order);
//
// Inputs:
//           A - a square matrix polytope
//           order - the highest order, nonnegative
//
// Outputs:
//           sum - the matrix polytope of sum_{i=0}^{order} A^i / i!
//           power - the matrix polytope of A^order
//
// See also: expm_independent, expm_independent_mixed

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matPolytope/expmInd.m
// CORA: matrixSet/@matPolytope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/mat_exp/private/priv_polytope_series.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void priv_check_polytope_expm(const Polytope &A, int64_t order, int64_t max_order) {
    // 1. one square set
    if (!(A.elem_rank() == 2 && A.V().ndim() == 2 && A.dim(1) == A.dim(2))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("one square matrix polytope"));
    }
    // 2. nonnegative orders
    if (!(order >= 0 && max_order >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the orders must be nonnegative"));
    }
}

std::pair<Polytope, Polytope> priv_polytope_series(const Polytope &A, int64_t order) {
    // 1. the identity, the sum and the running power
    Polytope power = mat_exp::matrix_power(A, 0), sum = power;
    // 2. the factorial of the current order
    double factorial = 1.0;
    // 3. one term per order: the power over the factorial
    for (int64_t i = 1; i <= order; ++i) {
        factorial *= double(i);
        power = power.matmul(A).compact("V");
        const Tensor term = power.vertex_matrices() * (1.0 / factorial);
        sum = sum.plus(Polytope::matrix(term)).compact("V");
    }
    // 4. the sum and the highest power
    return {sum, power};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
