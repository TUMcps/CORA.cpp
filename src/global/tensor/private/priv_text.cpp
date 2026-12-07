// priv_text - a helper of the functions of Tensor that several files share
//
// See also: priv_text.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_text.h"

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

std::string priv_text(const Shape &s) {
    std::string text = "(";
    for (int64_t i = 0; i < s.size(); ++i) {
        text += (i ? ", " : "") + std::to_string(s[i]);
    }
    return text + ")";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
