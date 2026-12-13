// vertex_matrices - the vertices of an interval matrix, as matrices
//
// Every entry takes one of its two ends, which gives up to 2^(r c) distinct matrices. They are
// sorted by the entries stacked column by column. The batch is flattened in row-major order. More
// than 20 entries (2^20 vertices) are Error::not_supported.
//
// Syntax:
//           V = A.vertex_matrices();
//
// Inputs:
//           A - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n) as a
//             column
//
// Outputs:
//           V - one tensor (K, r, c) per member of the batch, K the number of distinct vertices
//
// See also: representsa, vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/vertex_matrices.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_vec.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The corners of the stacked interval (..., n) as (..., 2^n, n): row c takes the upper end in
/// coordinate j where bit n - 1 - j of c is set.
Tensor aux_corners(const Interval &v, int64_t n) {
    const int64_t corners = int64_t(1) << n;
    std::vector<double> bits(corners * n);
    for (int64_t c = 0; c < corners; ++c) {
        for (int64_t j = 0; j < n; ++j) {
            bits[c * n + j] = double((c >> (n - 1 - j)) & 1);
        }
    }
    const Tensor upper = Tensor::like(v.inf(), bits, {corners, n});
    const Tensor lo = v.inf().expand_dims(-2), hi = v.sup().expand_dims(-2);
    return Tensor::where(upper, hi, lo);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::vertex_matrices are wrong.
void aux_check_inputs(const Interval &self) {
    const int64_t n = self.dim(1) * self.dim(2);
    if (!(n <= kMaxCornerCoordinates)) {
        CORA_FAIL(Error::not_supported, std::to_string(n) + " entries give 2^" + std::to_string(n) +
                                            " vertices, at most " +
                                            std::to_string(kMaxCornerCoordinates) +
                                            " entries are supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> Interval::vertex_matrices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the size
    const int64_t rows = dim(1), cols = dim(2), n = rows * cols;

    // 2. the matrices
    return cora::vertex_matrices(aux_corners(priv_vec(*this), n), rows, cols);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
