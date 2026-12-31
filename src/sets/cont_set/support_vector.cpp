// support_vector - the point of a set that is farthest in a direction
//
// The point x of the set with the largest value of d'x, that value, and for the zonotopes the
// factors of the generators that give x. The value is the one of support_function, bit for bit. x
// depends on the data as the value does, also in a batch, and passes gradients where the value
// passes them.
//
//           rho = d'x = max_{y in S} d'y
//
// Several points can attain the value; x is one of them. An empty member has no point: x is NaN.
// Where the value is infinite no point attains it, and x has infinite coordinates. A polynomial
// zonotope has no such point here, since its value is an upper bound (Error::noops).
//
// Syntax:
//           SupportVector best = S.support_vector(d);
//           auto [rho, x, factors] = S.support_vector(d, type);
//
// Inputs:
//           S - a set of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the value d'x, S.support_function(d, type) (...)
//           x - the point (..., n)
//           factors - the factors (..., m) of a Zonotope or a ConZonotope, else none
//
// See also: support_function, boundary_point

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/cont_set/private/priv_direction_bounds.h"
#include "sets/cont_set/private/priv_matrix_set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <limits>
#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises for a matrix set.
void aux_check_vectors(const ContSet &self) {
    if (priv_is_matrix_set(self)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SupportVector ContSet::support_vector(const Tensor &dir, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(*this);
        priv_check_directions(broadcast_operand(dir), dim(), type, 0);
    }

    // 1. directions with the axes of the elements
    const Tensor d = broadcast_operand(dir);

    // 2. the class checks the rest
    checks.hand_over();

    // 3. the point of the class; the least value has the point of the opposite direction
    const bool lower = type == "lower";
    SupportVector best = support_vector_impl(lower ? -d : d);
    // 4. an empty member, of the value -Inf or NaN, has no point
    const Tensor some = best.value.greater(
        best.value.full_like(best.value.shape(), -std::numeric_limits<double>::infinity()));
    const Tensor nan = best.x.full_like(best.x.shape(), std::numeric_limits<double>::quiet_NaN());
    best.x = Tensor::where(some.expand_dims(-1), best.x, nan);
    // 5. the least value is the negative of the largest one along the opposite direction
    if (lower) {
        best.value = 0.0 - best.value;
    }
    // 6. the value, the point and the factors
    return best;
}

SupportVector ContSet::support_vector_impl(const Tensor &) const {
    // 1. no operation
    priv_noops("support_vector", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
