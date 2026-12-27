// expm_independent - the enclosure of the matrix exponential of a matrix polytope
//
//           exp(M) in sum_{i=0}^{N} A^i / i! + E,   N = max_order
//
// The powers are the running product of the vertex matrices, the sum is the Minkowski sum of the
// terms, and E is the remainder box of the interval matrix of A (exponential_remainder), added as
// its corner matrices. After every product and sum the vertices inside the hull of the others are
// dropped (compact "V"), which keeps the set; CORALean keeps them all. The interval matrix of the
// remainder has 2^(n n) corners, so n <= 4.
//
// Syntax:
//           E = mat_exp::expm_independent(A, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm_independent(I, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm_independent(I, max_order, initial_order,
//             initial_power);
//           Zonotope Z = mat_exp::expm_independent(C, max_order);
//           E = mat_exp::expm(A);
//           E = mat_exp::expm(A, max_order);
//
// Inputs:
//           A - a square matrix polytope
//           max_order - the order of the series, nonnegative; optional for expm, default: 10
//           I - an interval matrix, for its forms (mat_exp)
//           initial_order - the order of initial_power
//           initial_power - a power of I
//           C - a matrix zonotope, for its form (mat_exp/zonotope)
//
// Outputs:
//           E - a matrix polytope that holds exp(M) for every M in A
//
// Guarantee: outer
//
// See also: expm_independent_mixed, exponential_remainder, matrix_power

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: matrixSet/@matPolytope/expm.m
// CORA: matrixSet/@matPolytope/expmInd.m
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExpmIndPolytope.lean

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

Polytope mat_exp::expm_independent(const Polytope &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_polytope_expm(A, 0, max_order);
    }

    // 1. the terms to max_order
    const Polytope sum = priv_polytope_series(A, max_order).first;
    // 2. the remainder box of the interval matrix, added as its corners
    const Interval E = exponential_remainder(A.interval_matrix(), max_order);
    return sum.plus(E.mat_polytope()).compact("V");
}

Polytope mat_exp::expm(const Polytope &A, int64_t max_order) {
    // 1. the series with independent terms
    return expm_independent(A, max_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
