// expm_independent_mixed - the matrix exponential of a matrix polytope in two parts
//
// The terms to the order K are a matrix polytope as in expm_independent; the rest of the series is
// an interval matrix, continued from [A] [A^K] with the interval matrix [A] of A and [A^K] of the
// K-th power.
//
// Syntax:
//           R = mat_exp::expm_independent_mixed(A, intermediate_order, max_order);
//           mat_exp::ExpmMixedResult R = mat_exp::expm_independent_mixed(I, intermediate_order,
//             max_order);
//           mat_exp::ZonotopeExpmMixedResult R = mat_exp::expm_independent_mixed(C,
//             intermediate_order, max_order);
//
// Inputs:
//           A - a square matrix polytope
//           intermediate_order - the order K of the matrix polytope part, nonnegative
//           max_order - the order of the series, nonnegative
//           I - an interval matrix, for its form (mat_exp)
//           C - a matrix zonotope, for its form (mat_exp/zonotope)
//
// Outputs:
//           R - R.enclosure the matrix polytope of the sum to K, R.remainder the interval matrix of
//             the rest: exp(M) lies in their sum for every M in A
//
// See also: expm_independent

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matPolytope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_polytope_series.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

mat_exp::PolytopeExpmMixedResult
mat_exp::expm_independent_mixed(const Polytope &A, int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_polytope_expm(A, intermediate_order, max_order);
    }

    // 1. the terms to the intermediate order, and the highest power
    const auto [sum, power] = priv_polytope_series(A, intermediate_order);
    // 2. the rest as an interval matrix, continued from [A] [A^K]
    const Interval box = A.interval_matrix();
    const Interval next = box.matmul(power.interval_matrix());
    return {sum, expm_independent(box, max_order, intermediate_order + 1, next).enclosure};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
