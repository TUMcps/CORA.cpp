// priv_halfspace_image - the image of a polytope in halfspace form under a matrix
//
// A zero matrix gives the origin. For halfspaces a scalar scales (a negative one flips the rows)
// and an invertible square M divides the rows (A / M): proved invertible by a right inverse with a
// small residual, or of full numerical and exact rank. A direction is dropped only if the numerical
// rank is that of the stored matrix in exact arithmetic, else Error::not_supported. Else the
// singular value decomposition M = U S V' splits the coordinates w = V'x: those with a singular
// value are kept, the others projected out, and the image is U_r z with z = S_r w, the rows (A V_r
// S_r^-1) U_r' together with the equalities U_perp' y = 0 if r < m. This covers any rank; the whole
// space maps to the whole space if M has full row rank. Not a batch except for invertible square
// matrices. Numerical: no proof covers the rounding of the divisions and decompositions.
//
// Syntax:
//           Polytope Pres = priv_halfspace_image(P, M);
//
// Inputs:
//           P - polytope of dimension n, in halfspace form
//           M - matrix (..., m, n)
//
// Outputs:
//           Pres - the image, of dimension m
//
// See also: Polytope::linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/polytope/halfspace_image

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "global/exact_rational.h"
#include "sets/cont_set/private/priv_certificates.h"
#include "sets/polytope/private/priv.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Rank decisions ----------------------------------------------------------------------------------

/// The rank of the matrix (m, n) as stored, by elimination in exact rational arithmetic.
int64_t aux_exact_rank(const Tensor &M) {
    const std::size_t m = std::size_t(M.shape()[0]), n = std::size_t(M.shape()[1]);
    const std::vector<double> data = M.data();
    std::vector<std::vector<ExactRational>> rows(m);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            rows[i].push_back(ExactRational::from_double(data[i * n + j]));
        }
    }
    // the next pivot's row is the rank so far
    std::size_t rank = 0;
    for (std::size_t j = 0; j < n && rank < m; ++j) {
        std::size_t pivot = rank;
        while (pivot < m && rows[pivot][j].is_zero()) {
            ++pivot;
        }
        if (pivot == m) {
            continue;
        }
        std::swap(rows[rank], rows[pivot]);
        for (std::size_t i = rank + 1; i < m; ++i) {
            if (rows[i][j].is_zero()) {
                continue;
            }
            const ExactRational factor = rows[i][j] / rows[rank][j];
            for (std::size_t c = j; c < n; ++c) {
                rows[i][c] = rows[i][c] - factor * rows[rank][c];
            }
        }
        ++rank;
    }
    return int64_t(rank);
}

/// Whether the square matrix M is invertible: a right inverse with a small residual proves it
/// however badly it is scaled, else the numerical and the exact rank must both be full.
bool aux_invertible(const Tensor &M) {
    const int64_t n = M.shape()[0];
    return priv_zonotope_full_dim_certificate(M.matrix_transpose()) ||
           (M.matrix_rank() == n && aux_exact_rank(M) == n);
}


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
    return {C.A, C.b, C.Ae, C.be};
}

/// The rows of A / M for an invertible square M, as MATLAB's mrdivide: (M' \ A')'.
Tensor aux_divide(const Tensor &A, const Tensor &M) {
    if (A.shape()[A.ndim() - 2] == 0) {
        return A;
    }
    const Tensor D = M.matrix_transpose().solve(A.matrix_transpose()).matrix_transpose();
    if (!std::isfinite(D.detach().abs().max().item())) {
        CORA_FAIL(Error::not_supported, std::string("the inverse of the matrix overflows"));
    }
    return D;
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
                  std::string("the image of halfspaces by a non-invertible matrix "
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
    if (m == n && (!single || aux_invertible(M))) {
        return Polytope(aux_divide(P.A(), M), P.b(), aux_divide(P.Ae(), M), P.be());
    }
    return std::nullopt;
}

/// The image by a non-invertible matrix: R^n of full rank stays R^m, else by the decomposition.
Polytope aux_image_by_decomposition(const Polytope &P, const Tensor &M) {
    const int64_t m = M.shape()[M.ndim() - 2];
    aux_require_single(M.ndim() == 2 && P.A().ndim() == 2);
    const int64_t r = M.matrix_rank();
    // a direction is dropped only if the matrix, as stored, does not have it
    if (r != aux_exact_rank(M)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the rank of the matrix is not decided in floating point (it is "
                              "badly scaled or nearly singular), so the image of halfspaces "
                              "could lose points"));
    }
    if (priv_is_fullspace(P) && r == m) {
        return Polytope::inf(m);
    }
    return aux_decomposed(P, M, r);
}


} // namespace


// ===========================================  MAIN  =========================================== //

Polytope priv_halfspace_image(const Polytope &P, const Tensor &M) {
    // 1. the zero matrix maps to the origin, whatever the set
    if (M.detach().abs().max().item() == 0.0) {
        return Polytope::origin(M.shape()[M.ndim() - 2]);
    }
    // 2. the images that the rows alone give: a scalar, an invertible matrix
    const std::optional<Polytope> by_rows = aux_image_of_rows(P, M);
    // 3. the answer, if there is one
    if (by_rows) {
        return *by_rows;
    }
    // 4. else by the decomposition of the matrix
    return aux_image_by_decomposition(P, M);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
