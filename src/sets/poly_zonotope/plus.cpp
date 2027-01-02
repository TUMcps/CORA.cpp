// plus - the Minkowski sum of a polynomial zonotope with a zonotope, an interval, a point or a set
//
// A zonotope, an interval or a point joins the independent part (a point moves the center). A
// polynomial zonotope adds its dependent generators on new factors: they get fresh identifiers
// (fresh_ids), so the exponents are block diagonal and the factors of the two sets are independent.
// exact_plus shares equal identifiers instead.
//
// Elements of two shapes broadcast as NumPy's, each generator as a whole (ContSet::tensor_shape);
// the sum has the shape of both.
//
// Syntax:
//           S = pZ.plus(Z);
//           S = pZ.plus(I);
//           S = pZ.plus(v);
//           S = pZ.plus(S2);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n
//           v - a point (n)
//           S2 - a polynomial zonotope of dimension n
//
// Outputs:
//           S - the sum; Error::dimension_mismatch if the dimensions differ
//
// See also: exact_plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The exponents of both sets over `all` identifiers, those of the first before the others.
Exponents aux_block_diagonal(const Exponents &E1, const Exponents &E2, std::size_t first,
                             std::size_t all) {
    Exponents E;
    for (const std::vector<int> &col : E1) {
        std::vector<int> c = col;
        c.resize(all, 0);
        E.push_back(std::move(c));
    }
    for (const std::vector<int> &col : E2) {
        std::vector<int> c(first, 0);
        c.insert(c.end(), col.begin(), col.end());
        E.push_back(std::move(c));
    }
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const Zonotope &Z) {
    if (self.tensor_elements() || Z.tensor_elements()) {
        return; // the sum of the independent set checks the shapes
    }
    // a single set of the dimension of this one
    if (!(Z.dim() == self.dim() && Z.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotope must be a single set of the dimension " +
                                                 std::to_string(self.dim()));
    }
}

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tensor &v) {
    // a point moves the center
    if (!(v.ndim() == 1 && v.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector of the dimension " + std::to_string(self.dim()));
    }
}

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (self.tensor_elements() && S.tensor_elements()) {
        return; // two shapes, which broadcast_shape checks
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}


// Tensors -----------------------------------------------------------------------------------------

/// The generators of Z as the independent ones of a polynomial zonotope, with the shape of Z.
PolyZonotope aux_independent(const Zonotope &Z) {
    const bool matrices = Z.elem_rank() == 2;
    const Shape shape = matrices ? Z.elem_shape() : Z.tensor_shape();
    const Zonotope V = with_tensor_shape(Z, Shape{matrices ? shape.numel() : Z.dim()});
    PolyZonotope S(V.center(), V.center().zeros_like({0, V.dim()}), V.generators(), {}, {},
                   detail::Verbatim{});
    return with_tensor_shape(std::move(S), shape);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::plus(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. tensors: the generators of Z as an independent set, whose shapes broadcast
    if (tensor_elements() || Z.tensor_elements()) {
        return plus(aux_independent(Z));
    }
    // 2. the sum
    return {c_ + Z.center(),     G_, Tensor::concat({GI_, Z.generators()}, -2), E_, id_,
            detail::Normalized{}};
}

// An interval is a zonotope.
PolyZonotope PolyZonotope::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. an interval matrix of the shape of the elements: as its vectors
    if (I.elem_rank() == 2 && tensor_elements()) {
        const Zonotope Z = with_tensor_shape(I, Shape{I.elem_shape().numel()}).zonotope();
        return plus(with_tensor_shape(Z, I.elem_shape()));
    }
    // 2. else its zonotope
    return plus(I.zonotope());
}

PolyZonotope PolyZonotope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(v));
    }

    // 1. tensors: a point with the axes of the elements
    const Tensor p = tensor_elements() ? broadcast_operand(v) : v;
    // 2. the sum
    return with_shape_of(PolyZonotope(c_ + p, G_, GI_, E_, id_, detail::Normalized{}), *this);
}

PolyZonotope PolyZonotope::plus(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. tensors: the sum of the vectors
    if (tensor_elements() || S.tensor_elements()) {
        return sum_of_tensors(S);
    }

    // 2. the factors of S get new identifiers, as blkdiag of the exponents: S is independent
    const std::vector<int64_t> fresh = fresh_ids(int64_t(S.id_.size()));
    // 3. identifiers: those of this set, then the new ones
    std::vector<int64_t> id = id_;
    id.insert(id.end(), fresh.begin(), fresh.end());
    // 4. the exponents of this set, then of S, each over all identifiers (0 for those of the other)
    Exponents E = aux_block_diagonal(E_, S.E_, id_.size(), id.size());
    // 5. the generators side by side, the exponents of the two sets stay distinct
    return {c_ + S.c_,
            Tensor::concat({G_, S.G_}, -2),
            Tensor::concat({GI_, S.GI_}, -2),
            std::move(E),
            std::move(id),
            detail::Normalized{}};
}

PolyZonotope PolyZonotope::sum_of_tensors(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. two shapes broadcast, each generator as a whole
    const std::optional<Shape> full = broadcast_shape(S);
    // 2. the sum of the vectors
    const PolyZonotope sum = priv_vectors(full ? broadcasted(*full) : *this)
                                 .plus(priv_vectors(full ? S.broadcasted(*full) : S));
    // 3. with the shape of both, or that of the one that holds tensors
    return full ? with_tensor_shape(sum, *full) : with_shape_of(with_shape_of(sum, S), *this);
}

PolyZonotope PolyZonotope::broadcasted(const Shape &full) const {
    // check inputs
    InputChecks checks;

    // 1. the center and every generator
    return {broadcast_elements(c_, full),
            broadcast_elements(G_, full),
            broadcast_elements(GI_, full),
            E_,
            id_,
            detail::Verbatim{}};
}

Set PolyZonotope::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
