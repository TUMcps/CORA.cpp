// priv_vec - the bounds of an interval matrix stacked column by column into one interval
//
// See also: priv_vec.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the interval matrix.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_vec.h"
#include "cora/cont_set/interval/interval.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval priv_vec(const Interval &I) {
    // 1. an interval of dimension n is its own column
    if (I.elem_rank() == 1) {
        return I;
    }
    // 2. the shape (..., rows, cols) of the bounds and the number of entries rows * cols
    std::vector<int64_t> shape = I.inf().shape();
    const int64_t entries = shape[shape.size() - 2] * shape.back();
    // 3. the shape (..., rows * cols) of the stacked bounds
    shape.pop_back();
    shape.back() = entries;
    // 4. the transposed bounds list the columns one after the other
    return {I.inf().matrix_transpose().reshape(shape), I.sup().matrix_transpose().reshape(shape)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
