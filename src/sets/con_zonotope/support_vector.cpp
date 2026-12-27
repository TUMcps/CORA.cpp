// support_vector - the point of a constrained zonotope that is farthest in a direction
//
// Without constraints the point of the zonotope. With constraints the factors s are the solution of
// the linear program behind the value, max d'(c + sum_j s_j g_j) with |s|_inf <= 1 and A s = b: up
// to the tolerance of the solver x lies in the set and attains the value. Not a batch.
//
// Syntax:
//           auto [rho, x, factors] = cz.support_vector(d);
//           auto [rho, x, factors] = cz.support_vector(d, type);
//
// Inputs:
//           cz - a constrained zonotope of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the point (..., n) of cz with d'x = rho, up to the tolerance of the solver
//           factors - the factors s (..., m) of the generators
//
// See also: support_function, priv_support

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <cstdint>
#include <limits>
#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless d is one finite direction.
void aux_check_direction(const Tensor &d) {
    priv_check_direction(d);
    if (d.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "a constrained set takes one direction");
    }
}

/// The empty set: the value -Inf and no point.
SupportVector aux_none(const Tensor &d, int64_t m) {
    return {d.full_like(Shape{}, -std::numeric_limits<double>::infinity()), d.zeros_like(),
            d.zeros_like({m})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SupportVector ConZonotope::support_vector_impl(const Tensor &d) const {
    // 1. no constraint: the zonotope
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).support_vector(d);
    }
    // 2. data that is not finite proves nothing, and a program has one direction
    priv_check_data(*this);
    aux_check_direction(d);
    // 3. the solution of the program over the factors
    const std::optional<PrivSupport> best = priv_support(priv_host_con_zonotope(*this), d.data());
    // 4. the empty set has none
    if (!best) {
        return aux_none(d, nr_generators());
    }
    // 5. as tensors
    return {Tensor::like(c_, {best->value}, Shape{}), Tensor::like(c_, best->point, d.shape()),
            Tensor::like(c_, best->factors, {nr_generators()})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
