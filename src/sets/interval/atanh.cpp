// atanh - the inverse hyperbolic tangent of an interval, elementwise
//
// atanh increases: [atanh(inf), atanh(sup)]. The bounds must lie in [-1, 1] (an empty member is not
// checked); otherwise the function raises Error::out_of_domain. At -1 or 1 a bound becomes -Inf or
// Inf. As in CORALean, atanh(x) = 0.5 log((1 + x) / (1 - x)), at the lower bound by its odd
// symmetry for x < 0.
//
// Syntax:
//           R = I.atanh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...), within [-1, 1]
//
// Outputs:
//           R - the interval [atanh(inf), atanh(sup)] with bounds (batch..., elem...)
//
// See also: atan2, Tensor::atanh

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/atanh.m
// CORALean: Global/Float/Atanh.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_check_domain.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 0.5 log((1 + x) / (1 - x)).
Tensor aux_atanh(const Tensor &x) {
    const Tensor one = x.ones_like();
    return (one + x).divide(one - x).log() * 0.5;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::atanh() const {
    // check inputs
    InputChecks checks;

    // 1. the domain
    priv_check_domain(*this, -1, 1);

    // 2. the lower bound: a negative one by the odd symmetry
    const Tensor lower =
        Tensor::where(inf_.less(inf_.zeros_like()), -aux_atanh(-inf_), aux_atanh(inf_));
    // 3. increasing
    return with(lower, aux_atanh(sup_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
