// priv_embed - an interval placed into the coordinates of a higher-dimensional space
//
// See also: priv_embed.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of project and lift.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_embed.h"
#include "cora/cont_set/interval/interval.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The source row of each of the N coordinates: dims[j] takes row j, the others the extra row m.
std::vector<int64_t> aux_source(const std::vector<int64_t> &dims, int64_t N, int64_t m) {
    std::vector<int64_t> source(N, m);
    for (int64_t j = 0; j < m; ++j) {
        source[dims[j]] = j;
    }
    return source;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval priv_embed(const Interval &I, int64_t N, const std::vector<int64_t> &dims, double lower,
                    double upper) {
    // 1. the rows m of I and the source row of each coordinate: row j goes to coordinate dims[j]
    const int64_t m = I.dim();
    std::vector<int64_t> source = aux_source(dims, N, m);
    // 2. the axis of the coordinates (coordinate j of an interval, row j of an interval matrix)
    const int axis = -static_cast<int>(I.elem_rank());
    // 3. the shape of the extra row m, the unoccupied one
    std::vector<int64_t> shape = I.inf().shape();
    shape[shape.size() + axis] = 1;
    // 4. the bounds with the extra row of the lower and the upper bound
    const Tensor low = Tensor::concat({I.inf(), I.inf().full_like(shape, lower)}, axis);
    const Tensor high = Tensor::concat({I.sup(), I.sup().full_like(shape, upper)}, axis);
    // 5. an interval of dimension N
    if (I.elem_rank() == 1) {
        return {low.take(source, axis), high.take(source, axis)};
    }
    // 6. an interval matrix
    return Interval::matrix(low.take(source, axis), high.take(source, axis));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
