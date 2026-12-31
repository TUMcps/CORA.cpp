// plus - the Minkowski sum of a constrained zonotope with a set or a point
//
// The sum is exact: the centers add, the generators of both join and the constraints sit on the
// block diagonal. A point moves the center. Both operands have one batch shape.
//
// Syntax:
//           cZres = cz.plus(S);
//           cZres = cz.plus(Z);
//           cZres = cz.plus(I);
//           cZres = cz.plus(v);
//           cZres = cz + S;
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           v - point (batch..., n)
//
// Outputs:
//           cZres - the sum, a constrained zonotope of dimension n
//
// See also: linear_map, Zonotope::plus
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@conZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of two sets after the checks of their batch shape and dimension.
ConZonotope aux_sum(const ConZonotope &cz, const ConZonotope &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(cz, S, true);
    }

    ConZonotope sum = with_shape_of(priv_minkowski_sum(cz, S), S);
    sum.share_tensor_shape(cz);
    return sum;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::plus are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &v) {
    if (!(is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector of " + std::to_string(self.dim()) +
                      " entries, got the shape " + shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::plus(const ConZonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. tensors of two shapes: the elements broadcast, each generator as a whole
    if (const std::optional<Shape> full = broadcast_shape(S)) {
        const auto wide = [&full](const ConZonotope &cz) {
            return with_tensor_shape(ConZonotope(cz.broadcast_elements(cz.c_, *full),
                                                 cz.broadcast_elements(cz.G_, *full), cz.F_),
                                     *full);
        };
        return aux_sum(wide(*this), wide(S));
    }
    // 2. the sum
    return aux_sum(*this, S);
}

ConZonotope ConZonotope::plus(const Zonotope &Z) const { return plus(ConZonotope(Z)); }

ConZonotope ConZonotope::plus(const Interval &I) const { return plus(ConZonotope(I)); }

ConZonotope ConZonotope::plus(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(p));
    }

    // 1. a point with the axes of the elements
    const Tensor v = broadcast_operand(p);

    // 2. the sum
    return with_shape_of(ConZonotope(c_ + v, G_, F_), *this);
}

Set ConZonotope::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
