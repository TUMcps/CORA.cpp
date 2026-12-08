// linear_map - the image of a polytope under a matrix
//
//                    M * P = {M x | x in P}
//
// The image is exact. A zero matrix gives the origin, a vertex set its mapped vertices (also in a
// batch), the whole space the whole space of the image if M has full row rank. For halfspaces a
// scalar scales (a negative one flips the rows) and an invertible square M divides the rows (A /
// M). Else the singular value decomposition M = U S V' splits the coordinates w = V'x: those with a
// singular value are kept, the others projected out, and the image is U_r z with z = S_r w, the
// rows (A V_r S_r^-1) U_r' together with the equalities U_perp' y = 0 if r < m. This covers any
// rank. Not a batch except for vertices and invertible square matrices.
//
// Syntax:
//           Pres = P.linear_map(M);
//           Pres = M * P;
//
// Inputs:
//           P - polytope of dimension n
//           M - matrix (..., m, n)
//
// Outputs:
//           Pres - the image, of dimension m
//
// See also: Polytope::plus, Polytope::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/blocks.h"
#include "global/format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The images --------------------------------------------------------------------------------------

/// The rows of the halfspaces mapped by the scalar c: the offsets scale, a negative c flips A.
Polytope aux_scale(const Polytope &P, const Tensor &M) {
    const double c = M.item();
    if (c == 0.0) {
        return Polytope::origin(P.dim());
    }
    Polytope::Constraints C = P.constraints();
    if (c < 0) {
        C.A = -C.A;
        C.b = -C.b;
    }
    C.b = C.b * c;
    C.be = C.be * c;
    if (P.is_v_rep() && !P.is_h_rep()) {
        return Polytope(P.V() * c);
    }
    return {C.A, C.b, C.Ae, C.be};
}

/// The rows of A / M for an invertible square M, as MATLAB's mrdivide: (M' \ A')'.
Tensor aux_divide(const Tensor &A, const Tensor &M) {
    if (A.shape()[A.ndim() - 2] == 0) {
        return A;
    }
    return M.matrix_transpose().solve(A.matrix_transpose()).matrix_transpose();
}


// By the decomposition ----------------------------------------------------------------------------

/// The image by the singular value decomposition of M (m, n) with rank r.
Polytope aux_decomposed(const Polytope &P, const Tensor &M, int64_t r) {
    const int64_t m = M.shape()[0], n = M.shape()[1];
    const std::array<Tensor, 3> usv = M.svd();
    const Tensor Ur = usv[0].slice(-1, 0, r), Vr = usv[2].slice(-1, 0, r);
    // the coordinates w = V'x: V_r S_r^-1 scaled, then the ones in the kernel of M
    const Tensor scaled = Vr.divide(usv[1].slice(-2, 0, r).matrix_transpose());
    const Tensor rotation = r < n ? Tensor::concat({scaled, null_space(M)}, -1) : scaled;
    const Polytope::Constraints C = P.constraints();
    Polytope::Constraints rotated{C.A.matmul(rotation), C.b, C.Ae.matmul(rotation), C.be};
    if (r < n) {
        // project the kernel coordinates out: the first r are z = S_r w
        std::vector<int64_t> keep(static_cast<std::size_t>(r));
        std::iota(keep.begin(), keep.end(), int64_t{0});
        const std::optional<HostH> z = priv_project_h(priv_host_h(rotated), keep);
        if (!z) {
            return Polytope::empty(m);
        }
        rotated = priv_tensors_h(C.A, *z);
    }
    // back to the space of the image: y = U_r z, and U_perp'y = 0 for the directions it misses
    const Tensor UrT = Ur.matrix_transpose();
    Tensor Ae = rotated.Ae.matmul(UrT), be = rotated.be;
    if (r < m) {
        Ae = Tensor::concat({Ae, null_space(M.matrix_transpose()).matrix_transpose()}, -2);
        be = Tensor::concat({be, be.zeros_like({m - r})}, -1);
    }
    return {rotated.A.matmul(UrT), rotated.b, Ae, be};
}


// Steps -------------------------------------------------------------------------------------------

/// Fails for a batch: the image by a non-invertible matrix supports a single set and matrix.
void aux_require_single(bool single) {
    if (!(single)) {
        CORA_FAIL(Error::not_supported,
                  std::string("linear_map: the image of halfspaces by a non-invertible matrix "
                              "supports a single set and matrix, not a batch"));
    }
}

/// The image of a polytope in halfspace form where the rows alone give it: a scalar scales the
/// set, an invertible square matrix divides the rows (a batch is assumed invertible); nothing
/// for the others.
std::optional<Polytope> aux_image_of_rows(const Polytope &P, const Tensor &M) {
    const int64_t m = M.shape()[M.ndim() - 2], n = P.dim();
    const bool single = M.ndim() == 2 && P.A().ndim() == 2;
    if (single && m == 1 && n == 1) {
        return aux_scale(P, M);
    }
    if (m == n && (!single || M.matrix_rank() == n)) {
        return Polytope(aux_divide(P.A(), M), P.b(), aux_divide(P.Ae(), M), P.be());
    }
    return std::nullopt;
}

/// The image by a non-invertible matrix: R^n of full rank stays R^m, else by the decomposition.
Polytope aux_image_by_decomposition(const Polytope &P, const Tensor &M) {
    const int64_t m = M.shape()[M.ndim() - 2];
    aux_require_single(M.ndim() == 2 && P.A().ndim() == 2);
    const int64_t r = M.matrix_rank();
    if (priv_is_fullspace(P) && r == m) {
        return Polytope::inf(m);
    }
    return aux_decomposed(P, M, r);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::linear_map are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &M) {
    if (!(M.defined() && M.ndim() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of the set), got the shape " +
                      shape_text(M.defined() ? M.shape() : Shape{}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. the zero matrix maps to the origin, whatever the set
    if (M.detach().abs().max().item() <= numerics::kPolytopeZeroMatrix) {
        return origin(M.shape()[M.ndim() - 2]);
    }
    // 2. the vertices map on columns, a fixed order of the product
    if (is_v_rep()) {
        return Polytope(M.matmul(V_.matrix_transpose()).matrix_transpose());
    }
    // 3. the images that the rows alone give: a scalar, an invertible matrix
    const std::optional<Polytope> by_rows = aux_image_of_rows(*this, M);
    // 4. the answer, if there is one
    if (by_rows) {
        return *by_rows;
    }
    // 5. else by the decomposition of the matrix
    return aux_image_by_decomposition(*this, M);
}

Set Polytope::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
