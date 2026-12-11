// priv_from_interval_matrix - an interval matrix as a matrix zonotope
//
// See also: priv_from_interval_matrix.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the matrix zonotope constructor from an interval matrix.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_from_interval_matrix.h"
#include "cont_set/zonotope/private/priv_stacking.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope priv_from_interval_matrix(const Interval &I) {
    // 1. the rows and columns of the matrix
    const int64_t n = I.inf().size(-2), m = I.inf().size(-1);
    // 2. the radius of every entry
    const Tensor radius = I.half_width();
    // 3. generator j holds the radius of the entry j (in column order) at that entry
    const Tensor diagonal = priv_stack_columns(radius).diag();
    // 4. every generator as a matrix of the shape of I, transposed
    const Tensor transposed = diagonal.reshape(priv_replace_tail(diagonal, 2, {n * m, m, n}));
    // 5. the matrix zonotope around the center
    return Zonotope::matrix(I.center(), transposed.matrix_transpose());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
