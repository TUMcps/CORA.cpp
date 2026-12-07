// priv_batch_with - a helper of the functions of Tensor that several files share
//
// See also: priv_batch_with.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_batch_with.h"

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

/// The axes of t but its last `drop`, followed by `append`.
Shape priv_batch_with(const Tensor &t, int drop, std::initializer_list<int64_t> append) {
    Shape s;
    for (int64_t d = 0; d + drop < t.ndim(); ++d) {
        s.push_back(t.shape()[d]);
    }
    for (const int64_t a : append) {
        s.push_back(a);
    }
    return s;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
