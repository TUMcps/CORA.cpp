// cart_prod - the Cartesian product of a zonotope with a zonotope, an interval or a point
//
// The centers stack and the generators sit on the block diagonal; a point adds zero entries to
// every generator. As the first operand, the point p is (n1).
//
// Syntax:
//           Zres = Z.cart_prod(Z2);
//           Zres = Z.cart_prod(I);
//           Zres = Z.cart_prod(p);
//           Zres = Zonotope::cart_prod(p, Z);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n2
//           I - an interval of dimension n2
//           p - a point (n2); (n1) as the first operand
//
// Outputs:
//           Zres - the product, exact, of dimension n + n2 in the order of the operands
//
// Guarantee: exact
//
// See also: plus, ContSet cart_prod

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Zeros of the batch shape of `like` with `rows` rows and `cols` columns.
Tensor aux_zeros(const Tensor &like, int64_t rows, int64_t cols) {
    Shape shape = like.shape();
    shape[shape.size() - 2] = rows;
    shape.back() = cols;
    return like.zeros_like(shape);
}

/// The leading (batch) axes of a tensor whose last `elem` axes are not.
std::vector<int64_t> aux_batch(const Tensor &t, int elem) {
    const std::vector<int64_t> shape = t.shape();
    return {shape.begin(), shape.end() - elem};
}

/// The product of two zonotopes: centers join, generators on the block diagonal.
Zonotope aux_blocks(const Zonotope &Z1, const Zonotope &Z2) {
    const Tensor &G1 = Z1.generators(), &G2 = Z2.generators();
    const int64_t n1 = Z1.dim(), n2 = Z2.dim(), m1 = G1.size(-2), m2 = G2.size(-2);
    // G1 with zeros to its right, zeros with G2 to their right, one above the other
    const Tensor top = Tensor::concat({G1, aux_zeros(G1, m1, n2)}, -1);
    const Tensor bottom = Tensor::concat({aux_zeros(G2, m2, n1), G2}, -1);
    const Zonotope S{Tensor::concat({Z1.center(), Z2.center()}, -1),
                     Tensor::concat({top, bottom}, -2)};
    // the second set adds new factors
    return priv_joined_ids(S, Z1, Z2);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::cart_prod are wrong.
void aux_check_inputs(int64_t elem_rank, const Zonotope &Z2, const Tensor &c) {
    if (elem_rank == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    if (!(elem_rank == 1 && Z2.elem_rank() == 1 && aux_batch(c, 1) == aux_batch(Z2.center(), 1))) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes must have the same batch shape, got " +
                                                 shape_text(c.shape()) + " and " +
                                                 shape_text(Z2.center().shape()));
    }
}

/// Raises if the inputs of Zonotope::cart_prod are wrong.
void aux_check_inputs(int64_t elem_rank, const Interval &I, const Tensor &c) {
    if (elem_rank == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    // an interval of column bounds, as its zonotope
    if (!(elem_rank == 1 && I.elem_rank() == 1 && aux_batch(c, 1) == aux_batch(I.inf(), 1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval must be an interval of the batch shape of the "
                  "zonotope, got the shape " +
                      shape_text(I.inf().shape()));
    }
}

/// Raises if the inputs of Zonotope::cart_prod are wrong.
void aux_check_inputs(int64_t elem_rank, const Tensor &p) {
    if (elem_rank == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    // a point (..., n2); the product adds its coordinates
    if (!(elem_rank == 1 && p.ndim() >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector (n), got the shape " + shape_text(p.shape()));
    }
}

/// Raises if the inputs of Zonotope::cart_prod are wrong.
void aux_check_inputs(const Zonotope &Z, const Tensor &p) {
    if (Z.elem_rank() == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    if (!(Z.elem_rank() == 1 && p.ndim() >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector (n), got the shape " + shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The product -------------------------------------------------------------------------------------

Zonotope Zonotope::cart_prod(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_, Z2, c_);
    }

    // 1. product: block-diagonal generators
    return aux_blocks(*this, Z2);
}

Zonotope Zonotope::cart_prod(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_, I, c_);
    }

    // 1. product with the zonotope of the interval
    return aux_blocks(*this, I.zonotope());
}

Zonotope Zonotope::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_, p);
    }

    // 1. dimension of the point
    const int64_t n2 = p.size(-1);
    // 2. product: the point has no generators, its entries of every generator are zero
    return priv_keep_ids(
        {Tensor::concat({c_, p}, -1), Tensor::concat({G_, aux_zeros(G_, G_.size(-2), n2)}, -1)},
        *this);
}

Zonotope Zonotope::cart_prod(const Tensor &p, const Zonotope &Z) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, p);
    }

    // 1. dimension of the point
    const int64_t n1 = p.size(-1);
    // 2. product: the point has no generators, its entries of every generator are zero
    return priv_keep_ids(
        {Tensor::concat({p, Z.center()}, -1),
         Tensor::concat({aux_zeros(Z.generators(), Z.nr_generators(), n1), Z.generators()}, -1)},
        Z);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
