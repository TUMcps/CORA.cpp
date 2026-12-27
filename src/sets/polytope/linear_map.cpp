// linear_map - the image of a polytope under a matrix
//
//                    M * P = {M x | x in P}
//
// Of a matrix polytope it is the product M X with every matrix X; a 1 x 1 matrix M scales it.
// matmul_right is X M, and matmul the product of two matrix polytopes: the hull of the products of
// their vertices holds every product X Y. The image is exact. A vertex set maps its vertices, also
// in a batch (a zero matrix gives the origin), by a product summed in a fixed order on lean. The
// image of halfspaces is computed in private/priv_halfspace_image.cpp. An interval matrix [M] =
// T + [-R, R] gives an enclosure of a bounded polytope: T P plus the box of the radius R times the
// largest |x| in P.
//
// Syntax:
//           Pres = P.linear_map(M);
//           Pres = M * P;
//           Pres = P.linear_map(I);
//           Pres = A.matmul_right(N);
//           Pres = A.matmul(B);
//
// Inputs:
//           P - polytope of dimension n
//           M - matrix (..., m, n); of a matrix polytope (..., m, r) or (1, 1)
//           I - an interval matrix: an Interval with bounds (m, n)
//           A - a matrix polytope with vertex matrices (r, c)
//           B - a matrix polytope with vertex matrices (c, k); a 1 x 1 set multiplies every entry
//           N - matrix (..., c, k) or (1, 1)
//
// Outputs:
//           Pres - the image, of dimension m; for an interval matrix a set that contains it
//
// See also: Polytope::plus, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/mtimes.m
// CORA: matrixSet/@matPolytope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::linear_map are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &M) {
    if (!(M.defined() && M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.defined() ? M.shape() : Shape{}));
    }
}

/// Raises if the interval matrix does not fit a single vector polytope.
void aux_check_inputs(const Polytope &self, const Interval &M) {
    if (self.elem_rank() != 1 || (self.is_h_rep() ? self.A() : self.V()).ndim() != 2) {
        CORA_FAIL(Error::not_supported, "an interval matrix maps a single polytope of vectors");
    }
    if (!(M.elem_rank() == 2 && M.inf().ndim() == 2 && M.inf().size(-1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.inf().shape()));
    }
}

/// Whether the elements of a matrix polytope are numbers (1, 1), which multiply every matrix.
bool aux_is_number(const Polytope &self) {
    return self.elem_shape()[0] == 1 && self.elem_shape()[1] == 1;
}

/// Raises if the factors of a matrix product of Polytope do not fit.
void aux_check_inputs(const Polytope &self, const Polytope &Q) {
    if (!(self.elem_rank() == 2 && Q.elem_rank() == 2 &&
          (self.elem_shape()[1] == Q.elem_shape()[0] || aux_is_number(self) || aux_is_number(Q)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "matmul needs two matrix polytopes of shapes (r, c) and (c, k), got " +
                      shape_text(self.elem_shape()) + " and " + shape_text(Q.elem_shape()));
    }
}

/// Raises if the inputs of Polytope::matmul_right are wrong.
void aux_check_inputs(const Tensor &N, const Polytope &self) {
    if (!(self.elem_rank() == 2 && N.defined() && N.ndim() >= 2 &&
          (N.size(-2) == self.elem_shape()[1] || (N.ndim() == 2 && N.numel() == 1)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "matmul_right needs a matrix polytope and a matrix with as many rows as its "
                  "elements have columns, got the shape " +
                      shape_text(N.defined() ? N.shape() : Shape{}));
    }
}

/// Raises if the matrix of Polytope::linear_map does not fit the matrices of a matrix polytope.
void aux_check_matrix_map(const Polytope &self, const Tensor &M) {
    const int64_t r = self.elem_shape()[0];
    if (!(M.defined() && M.ndim() >= 2 && (M.size(-1) == r || (M.ndim() == 2 && M.numel() == 1)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(r) +
                      " columns (the rows of the elements), got the shape " +
                      shape_text(M.defined() ? M.shape() : Shape{}));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The largest |x_i| over the box, which must be finite.
Tensor aux_magnitudes(const Interval &box) {
    const Tensor largest = box.inf().abs().maximum(box.sup().abs());
    if (largest.isfinite().min().item() == 0.0) {
        CORA_FAIL(Error::not_supported, "an interval matrix maps a bounded polytope only");
    }
    return largest;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        elem_rank_ == 2 ? aux_check_matrix_map(*this, M) : aux_check_inputs(*this, M);
    }

    // 1. a matrix polytope: M X for every vertex matrix X, or its multiple by a number
    if (elem_rank_ == 2) {
        const Tensor W = vertex_matrices();
        return matrix(M.numel() == 1 && rows_ != 1 ? W * M.item() : M.expand_dims(-3).matmul(W));
    }
    // 2. halfspaces: their own image
    if (!is_v_rep()) {
        return priv_halfspace_image(*this, M);
    }
    // 3. a zero matrix maps every vertex to the origin
    if (M.detach().abs().max().item() == 0.0) {
        return origin(M.shape()[M.ndim() - 2]);
    }
    // 4. the vertices map on columns, a fixed order of the product
    return Polytope(M.matmul(V_.matrix_transpose()).matrix_transpose());
}

Polytope Polytope::linear_map(const Interval &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. the box of the polytope
    const Interval box = interval();
    // 2. the empty set has no image
    if (box.is_empty()) {
        return empty(M.inf().size(-2));
    }
    // 3. what the radius of the matrix adds: at most R |x| in each coordinate
    const Tensor reach = M.half_width().matmul(aux_magnitudes(box).expand_dims(-1)).squeeze(-1);
    // 4. the image under the center, plus that box
    return linear_map(M.center()).plus(Interval(-reach, reach));
}

Polytope Polytope::matmul_right(const Tensor &N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(N, *this);
    }

    // 1. X N for every vertex matrix X, or its multiple by a number
    const Tensor W = vertex_matrices();
    return matrix(N.numel() == 1 && W.size(-1) != 1 ? W * N.item() : W.matmul(N.expand_dims(-3)));
}

Polytope Polytope::matmul(const Polytope &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. the vertex matrices paired on two axes
    const Tensor A = vertex_matrices().expand_dims(-3), B = Q.vertex_matrices().expand_dims(-4);
    // 2. all products of a vertex of each; a set of numbers multiplies every entry
    const bool numbers = aux_is_number(*this) || aux_is_number(Q);
    return matrix(priv_flatten_pairs(numbers ? A.multiply(B) : A.matmul(B)));
}

Set Polytope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
