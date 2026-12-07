// priv_on_columns - a helper of the functions of NonlinDASys that several files share
//
// See also: priv_on_columns.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

namespace cora::dynamics {

/// f or g at rows (N, ...) or vectors, through the function `on_columns` of CORA's columns.
template <class OnColumns>
Tensor priv_on_columns(const Tensor &x, const Tensor &y, const Tensor &u,
                       const OnColumns &on_columns) {
    // a vector is one column, the rows of a matrix its columns
    const bool vector = x.shape().size() == 1;
    const auto columns = [](const Tensor &t) {
        return t.shape().size() == 1 ? t.expand_dims(-1) : t.matrix_transpose();
    };
    const Tensor out = on_columns(columns(x), columns(y), columns(u));
    return vector ? out.squeeze(-1) : out.matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
