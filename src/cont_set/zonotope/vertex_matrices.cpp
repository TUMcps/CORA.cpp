// vertex_matrices - the vertices of a matrix zonotope as matrices
//
// The corner matrices C +- G_1 +- ... +- G_h, without repetition and in ascending lexicographic
// order of the stacked matrices. They are the generating points of the polytope of the extreme
// points, and all of them when the generators are in general position. At most 20 generators.
//
// Syntax:
//           V = A.vertex_matrices();
//
// Inputs:
//           A - a matrix zonotope with center (rows, cols)
//
// Outputs:
//           V - for each batch member the matrices at the corners (K, rows, cols)
//
// See also: Interval::vertex_matrices, stacked

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/vertex_matrices.h"
#include "cont_set/zonotope/private/priv_stacking.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The signs of the 2^h corners, as rows (2^h, h): row k has +1 where bit h - 1 - j of k is set,
/// else -1.
Tensor aux_corner_signs(const Tensor &like, int64_t h) {
    const int64_t K = int64_t(1) << h;
    std::vector<double> signs(static_cast<std::size_t>(K * h));
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t j = 0; j < h; ++j) {
            signs[std::size_t(k * h + j)] = ((k >> (h - 1 - j)) & 1) ? 1.0 : -1.0;
        }
    }
    return Tensor::like(like, signs, {K, h});
}

/// The sum of the signed generators Gt (h, rows * cols) of every corner, added from the last to the
/// first: (2^h, rows * cols).
Tensor aux_signed_sums(const Tensor &S, const Tensor &Gt, int64_t entries) {
    const int64_t K = S.shape()[0], h = S.shape()[1];
    const std::vector<double> zeros(static_cast<std::size_t>(K * entries));
    Tensor sum = Tensor::like(S, zeros, {K, entries});
    for (int64_t j = h - 1; j >= 0; --j) {
        sum = sum + S.slice(-1, j, j + 1).multiply(Gt.slice(-2, j, j + 1));
    }
    return sum;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::vertex_matrices are wrong.
void aux_check_inputs(const Zonotope &self) {
    if (!(self.elem_rank() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("vertex_matrices: a matrix zonotope (Zonotope::matrix)"));
    }
    const int64_t h = self.nr_generators();
    if (!(h <= kMaxCornerCoordinates)) {
        CORA_FAIL(Error::not_supported, "vertices: " + std::to_string(h) + " generators give 2^" +
                                            std::to_string(h) + " corners, at most " +
                                            std::to_string(kMaxCornerCoordinates) +
                                            " are supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> Zonotope::vertex_matrices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. number of generators, and the size of the matrices
    const int64_t h = nr_generators(), rows = c_.size(-2), cols = c_.size(-1);
    // 2. the signs of the corners
    const Tensor S = aux_corner_signs(c_, h);
    // 3. the generators as rows of vectors
    const Tensor Gt = priv_stack_generators(G_).matrix_transpose();
    // 4. the signed generators of every corner, added from the last to the first
    const Tensor sum = aux_signed_sums(S, Gt, rows * cols);
    // 5. the center added
    const Tensor corners = priv_stack_columns(c_).matrix_transpose() + sum;
    // 6. matrices
    return cora::vertex_matrices(corners, rows, cols);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
