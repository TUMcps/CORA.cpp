// matrix_rank - the rank of a matrix: the singular values above a bound
//
// The number of singular values (by svd) that exceed the bound: tol if given, else max(n, m) eps
// times the largest singular value, eps the machine epsilon of the dtype. The zero matrix has rank
// 0. A tensor that needs gradients is detached first, with a warning once per process
// (Error::not_supported under GradientsScope). A tensor that is not one matrix of two axes raises
// Error::wrong_value.
//
// Syntax:
//           r = A.matrix_rank();
//           r = A.matrix_rank(tol);
//
// Inputs:
//           A - one matrix (n, m)
//           tol - the bound on the singular values, absolute; a negative value takes the default;
//             optional
//
// Outputs:
//           r - the rank, an integer from 0 to min(n, m)
//
// See also: svd, pinv

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cora {


// ===========================================  MAIN  =========================================== //

int64_t Tensor::matrix_rank(double tol) const {
    // 1. the operation has no gradient
    const Tensor x = detail::without_gradient(TensorOp::matrix_rank, *this);
    // 2. one matrix is needed
    if (x.ndim() != 2) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::matrix_rank: one matrix (n, m)");
    }
    // 3. the singular values, descending
    const std::vector<double> s = x.svd()[1].data();
    // 4. the zero matrix has rank 0
    if (s.empty()) {
        return 0;
    }
    // 5. the singular values above the bound count: given, else relative to the largest
    const double bound =
        tol >= 0 ? tol : double(std::max(size(-2), size(-1))) * machine_eps(dtype()) * s[0];
    // 6. the rank
    return std::count_if(s.begin(), s.end(), [&](double v) { return v > bound; });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
