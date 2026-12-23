// priv_inner_time_points - the time-point sets of the algorithm "inner" of LinearSys::reach
//
// Syntax:
//           X = priv_inner_time_points(X0, e_at, TBU, steps, technique, order);
//
// Inputs:
//           X0 - initial set (n)
//           e_at - the matrix exponential e^{A dt} (n, n)
//           TBU - the input of each step, T B U (n); none without an input set
//           steps - the number of steps
//           technique - the method of reduce_under_approx:
//             "yang"          the closest pair becomes its sum or difference
//             "raghuraman"    each short generator joins the big one it is most aligned with
//             "kochdumper"    the shortest generators become one
//             "sum"           the old name of "kochdumper"
//           order - the zonotope order of the reduction
//
// Outputs:
//           X - the sets at 0, dt, ..., steps dt: each the one before mapped by e^{A dt}, plus
//               T B U, reduced from inside
//
// See also: inner, Zonotope::reduce_under_approx

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: alg::Inner's loop, apart for the oracle test (the lean backend has no expm).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::vector<sets::Zonotope> priv_inner_time_points(const sets::Zonotope &X0, const Tensor &e_at,
                                                   const std::optional<sets::Zonotope> &TBU,
                                                   int64_t steps, const std::string &technique,
                                                   double order) {
    // 1. the initial set first
    std::vector<sets::Zonotope> out{X0};
    sets::Zonotope X = X0;
    // 2. each step: mapped, the input added, reduced from inside; it must be finite
    for (int64_t k = 0; k < steps; ++k) {
        X = X.linear_map(e_at);
        if (TBU) {
            X = X.plus(*TBU);
        }
        X = X.reduce_under_approx(technique, order);
        sets::priv_check_finite(X);
        out.push_back(X);
    }
    // 3. the sets at the step times
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
