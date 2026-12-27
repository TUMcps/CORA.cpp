// matrix_power - the powers of a square matrix polytope
//
// The identity for k = 0, A for k = 1, else the products of a vertex of A^(k-1) and one of A
// (Polytope::matmul): every product X_1 ... X_k of members lies in the hull, so X^k does. All
// products are kept, p^k vertices for p vertices. For k = 0 a set of shape (r, c) gives the
// identity of that shape, as CORA.
//
// Syntax:
//           B = mat_exp::matrix_power(A, k);
//           Zonotope Z = mat_exp::matrix_power(C, k);
//
// Inputs:
//           A - a matrix polytope, square for k >= 2
//           k - the exponent, a nonnegative integer
//           C - a matrix zonotope, for its form (mat_exp/zonotope)
//
// Outputs:
//           B - the matrix polytope that holds X^k for every X in A
//
// Guarantee: outer
//
// See also: Polytope::matmul

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matPolytope/mpower.m
// CORALean: ContSet/VPolytope/Float/Operations/Mpower.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identity (1, r, c) of the shape of the elements of A, one vertex.
Tensor aux_identity(const Polytope &A) {
    const int64_t r = A.dim(1), c = A.dim(2);
    const Tensor W = A.vertex_matrices();
    std::vector<double> entries(static_cast<std::size_t>(r * c), 0.0);
    for (int64_t i = 0; i < std::min(r, c); ++i) {
        entries[static_cast<std::size_t>(i * c + i)] = 1.0;
    }
    return Tensor::like(W, entries, {1, r, c});
}

/// A times itself exponent - 1 times, from the right.
Polytope aux_product(const Polytope &A, int64_t exponent) {
    Polytope power = A;
    for (int64_t i = 2; i <= exponent; ++i) {
        power = power.matmul(A);
    }
    return power;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of matrix_power are wrong.
void aux_check_inputs(const Polytope &A, int64_t exponent) {
    if (!(A.elem_rank() == 2 && A.V().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("one matrix polytope (Polytope::matrix)"));
    }
    if (!(exponent >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the exponent must be nonnegative"));
    }
    if (!(exponent < 2 || A.dim(1) == A.dim(2))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("powers from 2 on need a square matrix polytope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope mat_exp::matrix_power(const Polytope &A, int64_t exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, exponent);
    }

    // 1. the identity and the set itself
    if (exponent == 0) {
        return Polytope::matrix(aux_identity(A));
    }
    // 2. the running product times A from the right
    return aux_product(A, exponent);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
