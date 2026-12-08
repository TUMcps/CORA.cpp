// norm - the norm of the empty set
//
// The supremum of the norms over no point is -Inf, whatever the norm.
//
// Syntax:
//           v = E.norm();
//           v = E.norm(type);
//           v = E.norm(type, method);
//
// Inputs:
//           E - the empty set
//           type - the norm, a Tensor::Norm; does not change the value
//           method - any string; does not change the value
//
// Outputs:
//           v - -Inf, a number ()
//
// See also: ball_radius, Interval::norm

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/tensor/tensor.h"

#include <limits>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor EmptySet::norm_impl(Tensor::Norm, const std::string &) const {
    // 1. minus infinity
    return Tensor::zeros(Shape{}).full_like(Shape{}, -std::numeric_limits<double>::infinity());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
