// priv_prototype - a helper of the functions of Expr that several files share
//
// See also: priv_prototype.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <type_traits>
#include <vector>

namespace cora::tensor {

/// The prototype of the constants: the first variable, or none.
template <class T>
Tensor priv_prototype(const std::vector<T> &x) {
    if (x.empty()) {
        return Tensor();
    }
    if constexpr (std::is_same_v<T, Tensor>) {
        return x[0];
    } else {
        return x[0].lo;
    }
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
