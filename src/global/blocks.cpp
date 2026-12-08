// blocks - an orthonormal basis of the null space of a matrix, as MATLAB's null
//
// The threshold is relative to the largest singular value; k = 0 if A has full column rank.
//
// Syntax:
//           Tensor N = null_space(A);
//
// Inputs:
//           A - a matrix (p, m)
//
// Outputs:
//           N - (m, k): the right singular vectors of the singular values at most max(p, m) eps
//
// See also: blocks.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB calls null(A)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/blocks.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor null_space(const Tensor &A) {
    // 1. the size of the matrix
    const int64_t p = A.shape()[0], m = A.shape()[1];
    // 2. a wide matrix gets zero rows, so that the factorization has all m right singular vectors
    const Tensor square = p < m ? Tensor::concat({A, zeros_block(A, m - p, m)}, 0) : A;
    // 3. the singular value decomposition
    const std::array<Tensor, 3> usv = square.svd();
    // 4. the singular values
    const std::vector<double> s = usv[1].data();
    // 5. the largest of them
    const double largest = s.empty() ? 0.0 : s.front();
    // 6. the tolerance below which a value counts as zero
    const double tol = double(std::max(p, m)) * machine_eps(A.dtype()) * largest;
    // 7. the rank
    const int64_t rank = std::count_if(s.begin(), s.end(), [&](double x) { return x > tol; });
    // 8. the right singular vectors of the zero values
    return usv[2].slice(-1, rank, m);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
