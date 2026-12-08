// cart_prod - the Cartesian product of a polytope with a polytope, a box or a point
//
// The product is exact. The halfspaces sit on the block diagonal (a vertex polytope is converted to
// halfspaces first), or the result has all pairs of vertices if neither operand has halfspaces. A
// point p is the equalities I x = p. Both operands have one batch shape; a batch needs the
// halfspaces (or the vertices of both) of one shape.
//
// Syntax:
//           Pres = P.cart_prod(P2);
//           Pres = P.cart_prod(I);
//           Pres = P.cart_prod(p);
//           Pres = Polytope::cart_prod(p, P);
//
// Inputs:
//           P - polytope of dimension n
//           P2 - polytope of dimension n2
//           I - box of dimension n2
//           p - point (..., n2); as the first operand (n1), a single point
//
// Outputs:
//           Pres - the product of dimension n + n2, in the order of the operands
//
// See also: intersect, Zonotope::cart_prod

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/cartProd_.m
// CORA: contSet/@polytope/private/priv_cartProd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes and checks -------------------------------------------------------------------------------

/// The tensor that holds the data of the polytope: its halfspaces' matrix or its vertices.
const Tensor &aux_data(const Polytope &P) { return P.is_h_rep() ? P.A() : P.V(); }

/// The leading (batch) axes of the data.
std::vector<int64_t> aux_batch(const Polytope &P) {
    const std::vector<int64_t> shape = aux_data(P).shape();
    return {shape.begin(), shape.end() - 2};
}

/// Raises if the product is refused: the polytopes must have one batch shape.
void aux_check_inputs(const Polytope &P1, const Polytope &P2) {
    if (aux_batch(P1) == aux_batch(P2)) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "cart_prod: the sets must have the same batch shape, got " +
                  shape_text(aux_data(P1).shape()) + " and " + shape_text(aux_data(P2).shape()));
}

/// Raises if the point is refused: it must be a vector (..., n).
void aux_check_point(const Tensor &p) {
    if (!p.defined() || p.ndim() < 1) {
        CORA_FAIL(Error::dimension_mismatch, "cart_prod: the point must be a vector (n)");
    }
    if (p.ndim() != 1) {
        CORA_FAIL(
            Error::not_supported,
            "cart_prod: the Cartesian product is only supported for single points, got the shape " +
                shape_text(p.shape()));
    }
}


// The product -------------------------------------------------------------------------------------

/// The point as a polytope: the equalities I x = p.
Polytope aux_point(const Tensor &p) {
    const int64_t n = p.size(-1);
    const Tensor column = p.expand_dims(-1);
    return {zeros_block(column, 0, n), zeros_block(column, 0, 1).squeeze(-1),
            identity_block(column, n), p};
}

/// Raises if the product with a point is refused.
void aux_check_inputs(const Polytope &P, const Tensor &p) {
    aux_check_point(p);
    aux_check_inputs(P, aux_point(p));
}

/// Raises if the product of a point with a polytope is refused.
void aux_check_inputs(const Tensor &p, const Polytope &P) {
    aux_check_point(p);
    aux_check_inputs(aux_point(p), P);
}

/// The product: the pairs of vertices if no operand has halfspaces, else the block diagonal.
Polytope aux_product(const Polytope &P1, const Polytope &P2) {
    if (!P1.is_h_rep() && !P2.is_h_rep()) {
        const int64_t n1 = P1.dim(), n2 = P2.dim(), m1 = P1.V().size(-2), m2 = P2.V().size(-2);
        if (m1 * m2 == 0) {
            return Polytope(zeros_block(P1.V(), 0, n1 + n2));
        }
        // [repelem(V1, 1, m2); repmat(V2, 1, m1)] in rows: the vertex pairs side by side
        std::vector<int64_t> first(std::size_t(m1 * m2)), second(std::size_t(m1 * m2));
        for (int64_t k = 0; k < m1 * m2; ++k) {
            first[std::size_t(k)] = k / m2;
            second[std::size_t(k)] = k % m2;
        }
        return Polytope(Tensor::concat({P1.V().take(first, -2), P2.V().take(second, -2)}, -1));
    }
    const Polytope::Constraints C1 = P1.constraints(), C2 = P2.constraints();
    return {Tensor::block_diag({C1.A, C2.A}), Tensor::concat({C1.b, C2.b}, -1),
            Tensor::block_diag({C1.Ae, C2.Ae}), Tensor::concat({C1.be, C2.be}, -1)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// With a polytope ---------------------------------------------------------------------------------

Polytope Polytope::cart_prod(const Polytope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P2);
    }

    // 1. the product
    return aux_product(*this, P2);
}

Polytope Polytope::cart_prod(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, priv_polytope_of_interval(I));
    }

    // 1. a box is the polytope of its bounds
    const Polytope P2 = priv_polytope_of_interval(I);
    // 2. the product
    return aux_product(*this, P2);
}


// With a point ------------------------------------------------------------------------------------

Polytope Polytope::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. a point is a polytope of one vertex
    const Polytope P2 = aux_point(p);
    // 2. the product
    return aux_product(*this, P2);
}

Polytope Polytope::cart_prod(const Tensor &p, const Polytope &P) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, P);
    }

    // 1. a point is a polytope of one vertex
    const Polytope P1 = aux_point(p);
    // 2. the product
    return aux_product(P1, P);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
