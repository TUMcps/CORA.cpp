// matrix_rank - the matrix_rank of Tensor
//
// Syntax:
//           res = T.matrix_rank();
//           res = T.matrix_rank(tol);
//
// Inputs:
//           tol - a double
//
// Outputs:
//           res - a int64_t
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

int64_t Tensor::matrix_rank(double tol) const {
    const Tensor x = detail::without_gradient(TensorOp::matrix_rank, *this);
    if (x.ndim() != 2) CORA_FAIL(Error::wrong_value, "CoraTensor::matrix_rank: one matrix (n, m)");
    const std::vector<double> s = x.svd()[1].data();
    if (s.empty()) return 0;
    const double bound =
        tol >= 0 ? tol : double(std::max(size(-2), size(-1))) * machine_eps(dtype()) * s[0];
    return std::count_if(s.begin(), s.end(), [&](double v) { return v > bound; });
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
