// polytope - the constructors of a polytope, checked
//
//           P = {x | A x <= b, Ae x = be}  or  P = conv(V)
//
// The polytope is held by its halfspaces or by its vertices. The halfspaces share one batch shape.
// A row of A with the offset +Inf holds everywhere and is dropped (not in a batch); an offset -Inf
// in b or +-Inf in be makes the set empty: it is flagged in the empty mask, with no vertices. In
// one dimension only the least and the greatest vertex are kept (one if they agree).
//
// Syntax:
//           Polytope P(V);
//           Polytope A = Polytope::matrix(W);
//           Polytope P(A, b);
//           Polytope P(A, b, Ae, be);
//           Polytope P = Polytope::equalities(Ae, be);
//           Polytope P(I);
//           Polytope P(E);
//           Polytope P(F);
//           Polytope P(Z);
//           Polytope P(cz);
//           Polytope P(bundle);
//           Polytope P(C);
//           Polytope P(poly);
//           Polytope P = Polytope::empty(n);
//           Polytope P = Polytope::inf(n);
//           Polytope P = Polytope::origin(n);
//
// Inputs:
//           V - vertices (batch..., p, n), one per row, p = 0 for none; finite unless n = 1
//           W - vertex matrices (batch..., p, r, c), finite
//           A - inequality matrix (batch..., m, n)
//           b - inequality offset (batch..., m)
//           Ae - equality matrix (batch..., k, n)
//           be - equality offset (batch..., k)
//           I - an interval of dimension n
//           E - the empty set of dimension n
//           F - the whole space of dimension n
//           Z - a zonotope of dimension n
//           cz - a constrained zonotope of dimension n
//           bundle - a zonotope bundle of dimension n
//           C - a capsule of dimension n; with a method: conversions.cpp
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           P - the polytope of the vertices V, or of the rows A x <= b and Ae x = be (no rows is
//             R^n); the one of the other set; the empty set; R^n; the set {0}
//           A - the matrix polytope of the vertex matrices W
//
// See also: empty, inf, constraints, conversions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@polytope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The leading (batch) axes of a matrix (elem 2) or a vector (elem 1).
std::vector<int64_t> aux_batch(const Tensor &t, int elem = 2) {
    const std::vector<int64_t> shape = t.shape();
    return {shape.begin(), shape.end() - elem};
}

/// The rows of a matrix or a batch of them (the second to last axis).
int64_t aux_rows(const Tensor &t) { return t.shape()[t.ndim() - 2]; }

/// Whether any entry of t is NaN.
bool aux_has_nan(const Tensor &t) { return t.numel() > 0 && t.detach().isnan().sum().item() > 0.0; }

/// Whether any entry of t is infinite.
bool aux_has_inf(const Tensor &t) { return t.numel() > 0 && t.detach().isinf().sum().item() > 0.0; }

/// Why the halfspaces are no polytope, if they are none.
void aux_check_h(const Tensor &A, const Tensor &b, const Tensor &Ae, const Tensor &be) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, text);
    };
    if (!A.defined() || !b.defined() || !Ae.defined() || !be.defined()) {
        return fail("the constraints must be tensors");
    }
    if (A.ndim() < 2 || Ae.ndim() < 2) {
        return fail("the constraint matrices must be matrices (..., rows, n), got " +
                    shape_text(A.shape()) + " and " + shape_text(Ae.shape()));
    }
    // the offsets are vectors (..., rows): one axis fewer than the matrices
    if (b.ndim() != A.ndim() - 1 || be.ndim() != Ae.ndim() - 1) {
        return fail("the offsets must be vectors (..., rows), got " + shape_text(b.shape()) +
                    " and " + shape_text(be.shape()));
    }
    // the rows of the matrices and of their offsets, and the columns of both matrices, must agree
    if (aux_rows(A) != b.size(-1)) {
        return fail("the number of rows does not hold between the arguments A and b: " +
                    shape_text(A.shape()) + " and " + shape_text(b.shape()));
    }
    if (aux_rows(Ae) != be.size(-1)) {
        return fail("the number of rows does not hold between the arguments Ae and be: " +
                    shape_text(Ae.shape()) + " and " + shape_text(be.shape()));
    }
    if (A.shape().back() != Ae.shape().back()) {
        return fail("the number of columns does not hold between the arguments A and Ae: " +
                    shape_text(A.shape()) + " and " + shape_text(Ae.shape()));
    }
    // a batch has one shape in all four parts
    if (aux_batch(A) != aux_batch(b, 1) || aux_batch(A) != aux_batch(Ae) ||
        aux_batch(A) != aux_batch(be, 1)) {
        return fail("the constraints must have one batch shape");
    }
}

/// Why the vertices are no polytope, if they are none.
void aux_check_v(const Tensor &V) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, text);
    };
    if (!V.defined()) {
        return fail("the vertices must be a tensor");
    }
    if (V.ndim() < 2) {
        return fail("the vertices must be a matrix (..., p, n), one per row, got " +
                    shape_text(V.shape()));
    }
    if (aux_has_nan(V)) {
        return fail("vertices have to be non-nan");
    }
    if (V.size(-1) > 1 && aux_has_inf(V)) {
        return fail("nD vertices for n > 1 have to be finite");
    }
}

/// The rows of the halfspaces with an offset that is not +Inf (all, if the offsets are finite).
std::vector<int64_t> aux_finite_rows(const Tensor &b) {
    const std::vector<double> values = b.data();
    std::vector<int64_t> keep;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!(std::isinf(values[i]) && values[i] > 0)) {
            keep.push_back(int64_t(i));
        }
    }
    return keep;
}

/// Whether an inequality offset is -Inf or an equality offset infinite: the set is empty.
bool aux_infeasible_offset(const Tensor &b, const Tensor &be) {
    for (const double x : b.data()) {
        if (std::isinf(x) && x < 0) {
            return true;
        }
    }
    for (const double x : be.data()) {
        if (std::isinf(x)) {
            return true;
        }
    }
    return false;
}


// Steps -------------------------------------------------------------------------------------------

/// The halfspaces without the rows of offset +Inf, which every point satisfies; a batch with such
/// a row is not supported.
std::pair<Tensor, Tensor> aux_without_infinite_rows(const Tensor &A, const Tensor &b) {
    if (b.size(-1) == 0) {
        return {A, b};
    }
    const std::vector<int64_t> keep = aux_finite_rows(b);
    if (int64_t(keep.size()) == b.numel()) {
        return {A, b};
    }
    if (A.ndim() > 2) {
        CORA_FAIL(Error::not_supported, "a batch with an infinite offset is not supported");
    }
    return {keep.empty() ? zeros_block(A, 0, A.shape().back()) : A.take(keep, -2),
            keep.empty() ? b.zeros_like({0}) : b.take(keep, -1)};
}

/// The extremes of the one-dimensional vertices: a single point if they agree.
Tensor aux_extremes_1d(const Tensor &V) {
    const Tensor lo = V.min(-2, true), hi = V.max(-2, true);
    const bool single = V.ndim() == 2 && within_tol(lo.item(), hi.item(), machine_eps());
    return single ? lo : Tensor::concat({lo, hi}, -2);
}


// Checks ------------------------------------------------------------------------------------------

/// The inequality block of equalities only: the equalities themselves if there are no rows, else
/// an empty block.
std::pair<Tensor, Tensor> aux_inequality_block(const Tensor &Ae, const Tensor &be) {
    const bool none = aux_rows(Ae) == 0;
    return {none ? Ae : zeros_block(Ae, 0, Ae.shape().back()),
            none ? be : zeros_block(Ae, 0, 1).squeeze(-1)};
}

/// Raises if the inputs of Polytope::matrix are wrong.
void aux_check_inputs(const Tensor &W) {
    if (!(W.defined() && W.ndim() >= 3 && W.size(-2) >= 1 && W.size(-1) >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the vertex matrices must be (..., p, r, c) with r, c >= 1, got " +
                      (W.defined() ? shape_text(W.shape()) : std::string("()")));
    }
    if (aux_has_nan(W) || aux_has_inf(W)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the vertex matrices have to be finite"));
    }
}

/// Raises if the inputs of Polytope::equalities are wrong.
void aux_check_inputs(const Tensor &Ae, const Tensor &be) {
    // the equalities are matrices over the same dimension
    if (!(Ae.defined() && be.defined() && Ae.ndim() >= 2 && be.ndim() >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the equalities must be a matrix (..., k, n) and "
                              "a vector (..., k)"));
    }
    const auto [A, b] = aux_inequality_block(Ae, be);
    aux_check_h(A, b, Ae, be);
    if (!(!aux_has_inf(be))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the equality offsets must be finite"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

Polytope::Polytope(Tensor V) : ContSet(kClassId), V_(std::move(V)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_v(V_);
    }

    // 1. no vertex: the empty set
    if (aux_rows(V_) == 0) {
        empty_ = EmptyMask::all_members();
    }
    // 2. in 1D only the extremes matter
    if (V_.size(-1) == 1 && aux_rows(V_) > 0) {
        V_ = aux_extremes_1d(V_);
    }
}

Polytope::Polytope(Tensor A, Tensor b, Tensor Ae, Tensor be)
    : ContSet(kClassId), A_(std::move(A)), b_(std::move(b)), Ae_(std::move(Ae)),
      be_(std::move(be)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_h(A_, b_, Ae_, be_);
    }

    // 1. an offset +Inf is satisfied by every point: the row goes
    std::tie(A_, b_) = aux_without_infinite_rows(A_, b_);
    // 2. an infeasible offset: the set is empty, and so has no vertices
    if (aux_infeasible_offset(b_, be_)) {
        V_ = zeros_block(A_, 0, A_.shape().back());
        empty_ = EmptyMask::all_members();
    }
}

Polytope::Polytope(const Tensor &A, Tensor b)
    : Polytope(A, std::move(b),
               A.defined() && A.ndim() >= 2 ? zeros_block(A, 0, A.shape().back()) : Tensor(),
               A.defined() && A.ndim() >= 2 ? zeros_block(A, 0, 1).squeeze(-1) : Tensor()) {}

Polytope Polytope::matrix(const Tensor &W) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(W);
    }

    // 1. the matrices stacked column by column, one vertex per row
    Polytope P(priv_stack_columns(W).squeeze(-1));
    // 2. the shape of the matrices
    P.elem_rank_ = 2;
    P.rows_ = W.size(-2);
    // 3. the matrix polytope
    return P;
}

// equalities only: an equality block without rows serves as the empty inequality block
Polytope Polytope::equalities(Tensor Ae, Tensor be) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Ae, be);
    }

    // 1. the inequality block: none
    auto [A, b] = aux_inequality_block(Ae, be);
    // 2. the set
    return Polytope(Parts{std::move(A), std::move(b), std::move(Ae), std::move(be), Tensor()});
}

Polytope::Polytope(Parts parts)
    : ContSet(kClassId, std::move(parts.empty)), A_(std::move(parts.A)), b_(std::move(parts.b)),
      Ae_(std::move(parts.Ae)), be_(std::move(parts.be)), V_(std::move(parts.V)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
