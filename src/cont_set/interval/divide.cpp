// divide - a box divided by a number, as CORA's interval.mrdivide with a scalar denominator
//
// Error::out_of_domain if a quotient is NaN (0/0 or Inf/Inf).
//
// Syntax:
//           Interval R = I.divide(d);
//           Interval R = I / d;
//
// Inputs:
//           d - the denominator, a number
//
// Outputs:
//           R - [min(inf/d, sup/d), max(inf/d, sup/d)]; (-Inf, Inf) for d = 0
//
// See also: times, Tensor::divide

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/mrdivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The quotients of the bounds by d. A NaN quotient fails, checks or not, as the algorithm cannot
/// go on.
std::pair<Tensor, Tensor> aux_quotients(const Tensor &inf, const Tensor &sup, double d) {
    const Tensor q1 = inf / d, q2 = sup / d;
    if (!(q1.isnan().maximum(q2.isnan()).max().item() == 0)) {
        CORA_FAIL(Error::out_of_domain,
                  std::string("divide: a quotient is NaN (validDomain inf ~= 0 && sup ~= 0)"));
    }
    return {q1, q2};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::divide(double d) const {
    // check inputs
    InputChecks checks;

    // 1. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 2. division by 0
    if (d == 0) {
        return with(inf_.full_like(inf_.shape(), -kInf), sup_.full_like(sup_.shape(), kInf));
    }
    // 3. the quotients at the ends
    const auto [q1, q2] = aux_quotients(inf_, sup_, d);
    // 4. ordered
    return with(q1.minimum(q2), q1.maximum(q2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
