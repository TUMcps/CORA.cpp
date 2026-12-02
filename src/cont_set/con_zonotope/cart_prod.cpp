// cart_prod - the Cartesian product of a constrained zonotope with a set or a point
//
// The centers stack, the generators and the constraints sit on the block diagonal. As the first
// operand the point p is (n1); one batch shape.
//
// Syntax:
//           cZres = cz.cart_prod(S);
//           cZres = cz.cart_prod(Z);
//           cZres = cz.cart_prod(I);
//           cZres = cz.cart_prod(p);
//           cZres = ConZonotope::cart_prod(p, cz);
//
// Inputs:
//           S - a constrained zonotope, a zonotope, a box or a point (n2), of any dimension
//           Z - a zonotope
//           I - a box (an interval)
//           p - a tensor
//
// Outputs:
//           cZres - exact, of dimension n + n2, in the order of the operands
//
// See also: intersect, Zonotope::cart_prod

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The leading (batch) axes of a tensor.
std::vector<int64_t> aux_batch(const Tensor &t) {
    const std::vector<int64_t> shape = t.shape();
    return {shape.begin(), shape.end() - 2};
}

/// Raises if the product is refused: the sets must have one batch shape.
void aux_check_inputs(const ConZonotope &cz1, const ConZonotope &cz2) {
    if (aux_batch(cz1.c().expand_dims(-1)) == aux_batch(cz2.c().expand_dims(-1))) return;
    CORA_FAIL(Error::dimension_mismatch,
              "cart_prod: the sets must have the same batch shape, got " +
                  shape_text(cz1.c().shape()) + " and " + shape_text(cz2.c().shape()));
}

/// The point p (n) as a set without generators.
ConZonotope aux_point(const Tensor &p) {
    return {p, zeros_block(p.expand_dims(-1), 0, p.size(-1))};
}

/// Raises if the point is refused.
void aux_check_point(const Tensor &p) {
    if (p.ndim() >= 1) return;
    CORA_FAIL(Error::dimension_mismatch,
              "cart_prod: the point must be a vector (n), got the shape " + shape_text(p.shape()));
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
    if (checks.on()) aux_check_inputs(*this, S);

    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;

    const ConZonotope S(Z);

    if (checks.on()) aux_check_inputs(*this, S);

    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Interval &I) const {
    // check inputs
    InputChecks checks;

    const ConZonotope S(I);

    if (checks.on()) aux_check_inputs(*this, S);

    return aux_product(*this, S);
}

// the point is refused before the product is formed
ConZonotope ConZonotope::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_point(p);

    // a point has no generators
    const ConZonotope S = aux_point(p);

    if (checks.on()) aux_check_inputs(*this, S);

    return aux_product(*this, S);
}

ConZonotope ConZonotope::cart_prod(const Tensor &p, const ConZonotope &cz) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_point(p);

    const ConZonotope S = aux_point(p);

    if (checks.on()) aux_check_inputs(S, cz);

    return aux_product(S, cz);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
