// cart_prod - the Cartesian product of a constrained zonotope with a set or a point
//
// The product is exact: the centers stack, the generators and the constraints sit on the block
// diagonal. Both operands have one batch shape. A point has no generators; as the first operand it
// is given as the first argument of the static form.
//
// Syntax:
//           cZres = cz.cart_prod(S);
//           cZres = cz.cart_prod(Z);
//           cZres = cz.cart_prod(I);
//           cZres = cz.cart_prod(p);
//           cZres = ConZonotope::cart_prod(p, cz);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n2
//           Z - zonotope of dimension n2
//           I - interval of dimension n2
//           p - point (batch..., n2), (batch..., n1) as the first operand
//
// Outputs:
//           cZres - the constrained zonotope of dimension n + n2 (n1 + n), in the order of the
//             operands
//
// See also: intersect, Zonotope::cart_prod

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The leading (batch) axes of a tensor.
std::vector<int64_t> aux_batch(const Tensor &t) {
    const std::vector<int64_t> shape = t.shape();
    return {shape.begin(), shape.end() - 2};
}

/// Raises if the product is refused: the centers must have one batch shape.
void aux_check_batch(const Tensor &c1, const Tensor &c2) {
    if (aux_batch(c1.expand_dims(-1)) == aux_batch(c2.expand_dims(-1))) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch, "the sets must have the same batch shape, got " +
                                             shape_text(c1.shape()) + " and " +
                                             shape_text(c2.shape()));
}

/// Raises if the product with a constrained zonotope is refused.
void aux_check_inputs(const ConZonotope &cz1, const ConZonotope &cz2) {
    aux_check_batch(cz1.c(), cz2.c());
}

/// Raises if the product with a zonotope is refused.
void aux_check_inputs(const ConZonotope &cz, const Zonotope &Z) {
    aux_check_batch(cz.c(), Z.center());
}

/// Raises if the product with an interval is refused.
void aux_check_inputs(const ConZonotope &cz, const Interval &I) {
    aux_check_batch(cz.c(), I.center());
}

/// The point p (n) as a set without generators.
ConZonotope aux_point(const Tensor &p) {
    return {p, zeros_block(p.expand_dims(-1), 0, p.size(-1))};
}

/// Raises if the point is refused.
void aux_check_point(const Tensor &p) {
    if (p.ndim() >= 1) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "the point must be a vector (n), got the shape " + shape_text(p.shape()));
}

/// Raises if the product with a point is refused.
void aux_check_inputs(const ConZonotope &cz, const Tensor &p) {
    aux_check_point(p);
    aux_check_batch(cz.c(), p);
}

/// Raises if the product of a point with a constrained zonotope is refused.
void aux_check_inputs(const Tensor &p, const ConZonotope &cz) {
    aux_check_point(p);
    aux_check_batch(p, cz.c());
}


// The product -------------------------------------------------------------------------------------

/// The product of two sets: centers stack, generators and constraints on the block diagonal.
ConZonotope aux_product(const ConZonotope &cz1, const ConZonotope &cz2) {
    return {Tensor::concat({cz1.c(), cz2.c()}, -1),
            (Tensor::block_diag(
                 {cz1.generators().matrix_transpose(), cz2.generators().matrix_transpose()}))
                .matrix_transpose(),
            priv_factor_product(cz1, cz2)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::cart_prod(const ConZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the product
    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. a zonotope is a set without constraints
    const ConZonotope S(Z);
    // 2. the product
    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. an interval is a set without constraints
    const ConZonotope S(I);
    // 2. the product
    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. a point has no generators
    const ConZonotope S = aux_point(p);
    // 2. the product
    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Tensor &p, const ConZonotope &cz) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, cz);
    }

    // 1. a point has no generators
    const ConZonotope S = aux_point(p);
    // 2. the product
    return aux_product(S, cz);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
