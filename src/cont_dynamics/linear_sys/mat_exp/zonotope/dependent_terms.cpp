// dependent_terms - the square and the second-order Taylor terms of a matrix zonotope
//
//           sq = r^2 M^2,   H = I + M r + M^2 r^2 / 2   for every matrix M of A
//
// sq has the center r^2 (C^2 + sum_i G_i^2 / 2) and the generators r^2 (C G_i + G_i C), r^2 G_i^2 /
// 2 and r^2 (G_i G_j + G_j G_i) for i < j (in lexicographic order), with the coefficients b_i, 2
// b_i^2 - 1 and b_i b_j. H has the center I + C r + sq.C / 2 and the generators sq.G / 2, with G_i
// r added to the first h of them, h the number of generators of A.
//
// Syntax:
//           auto [sq, H] = mat_exp::dependent_terms(A, r);
//           auto [sq, H] = mat_exp::dependent_terms(Z, r);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           r - the step
//
// Outputs:
//           sq - r^2 M^2 for every matrix M of A or Z: an interval matrix (..., n, n), or a matrix
//             zonotope
//           H - I + M r + M^2 r^2 / 2: an interval matrix (..., n, n), or a matrix zonotope
//
// Errors:
//           Error::dimension_mismatch - A is not square
//
// See also: expm_mixed, mat_exp::dependent_terms

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/dependentTerms.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv_stacking.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// G_i G_j + G_j G_i for every pair i < j of the generators (..., h, n, n), in lexicographic
/// order of the pairs.
Tensor aux_pair_products(const Tensor &G) {
    std::vector<int64_t> first, second;
    for (int64_t i = 0; i < G.size(-3); ++i) {
        for (int64_t j = i + 1; j < G.size(-3); ++j) {
            first.push_back(i);
            second.push_back(j);
        }
    }
    const Tensor Gi = G.take(first, -3), Gj = G.take(second, -3);
    return Gi.matmul(Gj) + Gj.matmul(Gi);
}


/// The square of A r: its center, and its generators (the products with the center, the squares
/// and the products of pairs of generators).
std::pair<Tensor, Tensor> aux_square(const Zonotope &A, double r) {
    const int64_t h = A.nr_generators();
    const double r_squared = r * r;
    const Tensor C = A.center().expand_dims(-3);
    // the squares of the generators, whose half goes to the center
    const Tensor squares = A.generators().matmul(A.generators());
    const Tensor sq_center =
        A.center().matmul(A.center()) * r_squared + (squares.sum(-3) * 0.5) * r_squared;
    Tensor sq_generators =
        priv_join((C.matmul(A.generators()) + A.generators().matmul(C)) * r_squared,
                  (squares * 0.5) * r_squared);
    if (h >= 2) {
        sq_generators = priv_join(sq_generators, aux_pair_products(A.generators()) * r_squared);
    }
    return {sq_center, sq_generators};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of dependent_terms are wrong.
void aux_check_inputs(const Zonotope &A) {
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dependent_terms: the matrix zonotope must be square, got the shape " +
                      shape_text(A.center().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Zonotope> mat_exp::dependent_terms(const Zonotope &A, double r) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. the square: its center and generators
    const auto [sq_center, sq_generators] = aux_square(A, r);
    // 2. the center of the sum with the identity
    const Tensor H_center =
        A.center().eye_like(A.center().size(-2)) + A.center() * r + sq_center * 0.5;
    // 3. half of the generators of the square
    const Tensor half = sq_generators * 0.5;
    // 4. the number of generators of A
    const int64_t h = A.nr_generators();
    // 5. the first generators of the sum also hold those of A r
    const Tensor H_generators = h == 0 ? half
                                       : priv_join(half.slice(-3, 0, h) + A.generators() * r,
                                                   half.slice(-3, h, half.size(-3)));
    // 6. the square and the sum
    return {Zonotope::matrix(sq_center, sq_generators), Zonotope::matrix(H_center, H_generators)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
