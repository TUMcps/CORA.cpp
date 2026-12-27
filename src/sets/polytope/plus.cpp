// plus - the Minkowski sum of a polytope with a polytope, an interval or a point
//
// The sum is exact. R^n absorbs, the empty set annihilates (up to 1e-10) and the origin is neutral.
// Two vertex sets sum to all pairs of vertices, the second varying slowest; the other pairs of
// forms sum their halfspaces (the projection of the block product). A point shifts the offsets b +
// A v and be + Ae v, and the vertices. Not a batch for halfspaces and for the checks.
//
// Syntax:
//           Pres = P.plus(S);
//           Pres = P.plus(I);
//           Pres = P.plus(v);
//
// Inputs:
//           P - polytope of dimension n
//           S - polytope of dimension n
//           I - interval of dimension n
//           v - vector (..., n)
//
// Outputs:
//           Pres - the sum, in the form of the operands (halfspaces unless both have vertices)
//
// Gradients:
//           differentiable, except the sum of two halfspace sets (a host program, no gradient)
//
// See also: Polytope::minus, Polytope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/plus.m
// CORA: matrixSet/@matPolytope/plus.m
// CORA: matrixSet/@matPolytope/simplePlus.m
// CORA: contSet/@polytope/private/priv_plus_minus_vector.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// All sums of a vertex of V1 (p1, n) and one of V2 (p2, n), the vertex of V2 varying slowest.
Tensor aux_vertex_sums(const Tensor &V1, const Tensor &V2) {
    std::vector<int64_t> batch = V1.shape();
    const int64_t n = batch.back(), p1 = batch[batch.size() - 2], p2 = V2.size(-2);
    batch.resize(batch.size() - 2);
    std::vector<int64_t> shape2 = batch, shape1 = batch, flat = batch;
    shape2.insert(shape2.end(), {p2, 1, n});
    shape1.insert(shape1.end(), {1, p1, n});
    flat.insert(flat.end(), {p2 * p1, n});
    return (V2.reshape(shape2) + V1.reshape(shape1)).reshape(flat);
}

/// The sum of two halfspace polytopes: the projection of their product (R^n or empty are the
/// callers' cases).
Polytope aux_halfspace_sum(const Polytope &P, const Polytope &S) {
    const Polytope::Constraints C1 = P.constraints(), C2 = S.constraints();
    const int64_t n = P.dim();
    const std::optional<HostH> sum = priv_plus_h(priv_host_h(C1), priv_host_h(C2));
    if (!sum) {
        return Polytope::empty(n);
    }
    const Polytope::Constraints C = priv_tensors_h(C1.A, *sum);
    return {C.A, C.b, C.Ae, C.be};
}

/// The sum of two single polytopes, after the cases of the empty set, the whole space and the
/// origin.
Polytope aux_single_sum(const Polytope &P, const Polytope &S) {
    const double tol = numerics::kPolytopeSum;
    const int64_t n = P.dim();
    // the empty set first: the sum with no point is empty, also with R^n (CORA gives R^n)
    if (P.representsa("emptySet", tol) || S.representsa("emptySet", tol)) {
        return Polytope::empty(n);
    }
    if (priv_is_fullspace(P, tol) || priv_is_fullspace(S, tol)) {
        return Polytope::inf(n);
    }
    // the origin changes nothing
    if (P.representsa("origin", tol)) {
        return S;
    }
    if (S.representsa("origin", tol)) {
        return P;
    }
    if (P.is_v_rep() && S.is_v_rep()) {
        return Polytope(aux_vertex_sums(P.V(), S.V()));
    }
    return aux_halfspace_sum(P, S);
}


// Steps -------------------------------------------------------------------------------------------

/// Whether both polytopes are single (not a batch).
bool aux_is_single(const Polytope &P, const Polytope &S) {
    return (P.is_h_rep() ? P.A() : P.V()).ndim() == 2 && (S.is_h_rep() ? S.A() : S.V()).ndim() == 2;
}

/// The halfspaces (A, b, Ae, be) of P shifted by v: A v on columns, a fixed order of the
/// product.
std::tuple<Tensor, Tensor, Tensor, Tensor> aux_shifted_halfspaces(const Polytope &P,
                                                                  const Tensor &v) {
    const Tensor column = v.expand_dims(-1);
    return {P.A(), P.b() + P.A().matmul(column).squeeze(-1), P.Ae(),
            P.be() + P.Ae().matmul(column).squeeze(-1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Whether matrices of the shapes a and b add: each size is equal or one of the two is 1.
bool aux_broadcasts(const Shape &a, const Shape &b) {
    return (a[0] == b[0] || a[0] == 1 || b[0] == 1) && (a[1] == b[1] || a[1] == 1 || b[1] == 1);
}

/// Raises if the inputs of Polytope::plus are wrong.
void aux_check_inputs(const Polytope &self, const Polytope &S) {
    if (!(S.elem_rank() == self.elem_rank() &&
          (self.elem_rank() == 1 || aux_broadcasts(self.elem_shape(), S.elem_shape())))) {
        CORA_FAIL(Error::dimension_mismatch, "the sets have elements of different shapes, " +
                                                 shape_text(self.elem_shape()) + " and " +
                                                 shape_text(S.elem_shape()));
    }
    if (!(self.elem_rank() == 2 || S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    // a batch: all sums of the vertices
    if (!(aux_is_single(self, S) || (self.is_v_rep() && S.is_v_rep()))) {
        CORA_FAIL(Error::not_supported,
                  std::string("the sum of halfspaces supports a single polytope, not a batch"));
    }
}

/// Raises if the inputs of Polytope::plus are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &v) {
    if (!(v.defined() && is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector (..., " + std::to_string(self.dim()) +
                      "), got the shape " +
                      (v.defined() ? shape_text(v.shape()) : std::string("()")));
    }
}

/// Raises if v is not a matrix of the shape of the elements of a matrix polytope.
void aux_check_matrix(const Polytope &self, const Tensor &v) {
    const Shape elem = self.elem_shape();
    if (!(v.defined() && v.ndim() >= 2 && (v.size(-2) == elem[0] || v.size(-2) == 1) &&
          (v.size(-1) == elem[1] || v.size(-1) == 1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the summand must be a matrix (..., " + std::to_string(elem[0]) + ", " +
                      std::to_string(elem[1]) + ") or broadcast to it, got the shape " +
                      (v.defined() ? shape_text(v.shape()) : std::string("()")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Sets --------------------------------------------------------------------------------------------

Polytope Polytope::plus(const Polytope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. matrix polytopes: all sums of a vertex of each, those of S varying fastest
    if (elem_rank_ == 2) {
        return matrix(priv_flatten_pairs(vertex_matrices().expand_dims(-3) +
                                         S.vertex_matrices().expand_dims(-4)));
    }

    // 2. single polytopes: the sum of the rows or the vertices
    if (aux_is_single(*this, S)) {
        return aux_single_sum(*this, S);
    }
    // 3. a batch: all sums of the vertices
    return Polytope(aux_vertex_sums(V_, S.V()));
}

Polytope Polytope::plus(const Interval &I) const { return plus(Polytope(I)); }


// Points ------------------------------------------------------------------------------------------

// A point shifts the offsets of the rows and the vertices, whatever forms are held.
Polytope Polytope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        elem_rank_ == 2 ? aux_check_matrix(*this, v) : aux_check_inputs(*this, v);
    }

    // 1. a matrix polytope: every vertex matrix shifted by the matrix v
    if (elem_rank_ == 2) {
        return matrix(vertex_matrices() + v.expand_dims(-3));
    }
    // 2. the parts of the shifted set
    Parts parts;
    // 3. emptiness stays
    parts.empty = empty_;
    // 4. the halfspaces shifted
    if (is_h_rep()) {
        std::tie(parts.A, parts.b, parts.Ae, parts.be) = aux_shifted_halfspaces(*this, v);
    }
    // 5. the vertices shifted
    if (is_v_rep()) {
        parts.V = V_ + v.expand_dims(-2);
    }
    // 6. the shifted polytope
    return Polytope(std::move(parts));
}

Set Polytope::translate_impl(const Tensor &v) const { return plus(v); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
