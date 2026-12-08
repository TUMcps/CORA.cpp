// priv_quad_map_rows - one output of the quadratic map of a zonotope, from its matrix
//
// The generators are the N halved squares, then the strictly lower triangle of M + M' in MATLAB's
// order.
//
// Syntax:
//           QuadRow row = priv_quad_map_single_row(M, N);
//           Shape s = priv_batch_shape(like, 1, 3);
//
// Inputs:
//           M - [c G]' Q [c G] (..., N+1, N+1) for N generators
//
// Outputs:
//           row - the center (..., 1, 1) and the generators (..., 1, N + N(N+1)/2) of the output
//
// See also: Zonotope::quad_map, ConZonotope::quad_map
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Shape priv_batch_shape(const Tensor &like, int64_t rows, int64_t cols) {
    // 1. the shape, filled with the batch axes of `like`
    Shape shape;
    // 2. the axes of `like` before its last two
    for (int64_t i = 0; i + 2 < like.ndim(); ++i) {
        shape.push_back(like.shape()[i]);
    }
    // 3. then rows and columns
    shape.push_back(rows);
    shape.push_back(cols);
    return shape;
}

QuadRow priv_quad_map_single_row(const Tensor &M, int64_t N) {
    // 1. the halved diagonal of the block of the generators: the first N generators
    const Tensor squares = M.slice(-2, 1, N + 1).slice(-1, 1, N + 1).diagonal() * 0.5;
    // 2. the center is M(0, 0) plus the halved squares
    const Tensor center = M.slice(-2, 0, 1).slice(-1, 0, 1) + squares.sum(-2, true);
    // 3. the positions of the strictly lower triangle, collected below
    std::vector<int64_t> lower;
    // 4. each column j has the entries below its diagonal, in the column-major vector of the matrix
    for (int64_t j = 0; j <= N; ++j) {
        for (int64_t r = j + 1; r <= N; ++r) {
            lower.push_back(r * (N + 1) + j);
        }
    }
    // 5. the generators from M + M' at those positions
    const Tensor mixed = lower.empty() ? M.zeros_like(priv_batch_shape(M, 1, 0))
                                       : (M + M.matrix_transpose())
                                             .reshape(priv_batch_shape(M, 1, (N + 1) * (N + 1)))
                                             .take(lower, -1);
    // 6. the center, and the halved squares followed by the mixed terms
    return {center, Tensor::concat({squares.matrix_transpose(), mixed}, -1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
