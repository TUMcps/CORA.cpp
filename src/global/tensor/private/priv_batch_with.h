// priv_batch_with - the shape of a tensor without its last axes, with axes appended
//
// See also: priv_batch_with.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

namespace cora {

/// The axes of t but its last `drop`, followed by `append`.
Shape priv_batch_with(const Tensor &t, int drop, std::initializer_list<int64_t> append);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
