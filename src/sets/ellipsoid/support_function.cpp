// support_function - the support function of an ellipsoid
//
//                    max_x d'x = d'q + sqrt(d' Q d)
//
// A point (Q = 0 up to the machine epsilon) gives d'q, the empty ellipsoid -Inf. The product d'(Q
// d) is summed in a fixed order, so the lean backend is bit-exact with the formalized definition.
//
// Syntax:
//           val = E.support_function(d);
//           val = E.support_function(d, type);
//
// Inputs:
//           E - ellipsoid of dimension n
//           d - direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           val - the maximum (...)
//
// See also: interval
//
// References:
//    [1] A. Kurzhanski et al. "Ellipsoidal Toolbox manual", EECS Technical Report
//        UCB/EECS-2006-46, 2006.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"

#include <limits>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Ellipsoid::support_function_impl(const Tensor &direction) const {
    // 1. the data in a range where no value is lost
    priv_check_range({q_, Q_.abs().sqrt()});
    // 2. the products of the column of the direction, (..., 1, 1), then (...)
    const Tensor d = direction.expand_dims(-1);
    // 3. the shape
    Shape shape = direction.shape();
    // 4. batch
    shape.pop_back();
    // 5. empty: minus infinity
    if (priv_is_empty(*this)) {
        return d.full_like(shape, -std::numeric_limits<double>::infinity());
    }
    // 6. d'(Q d), a fixed order, so lean is bit for bit
    const Tensor dt = d.matrix_transpose(), shift = dt.matmul(q_.expand_dims(-1)),
                 quadratic = dt.matmul(Q_.matmul(d));
    // 7. a point has no spread; the root of the placeholder 1 keeps its gradient finite
    const Tensor point =
        within_tol(Q_, Q_.zeros_like(), machine_eps(Q_.dtype())).all(-1, true).all(-2, true);
    // 8. the spread
    const Tensor spread =
        Tensor::where(point, quadratic.zeros_like(), quadratic.maximum(0.0).sqrt());
    // 9. the support function
    return shift.add(spread).squeeze(-1).squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
