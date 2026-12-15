// priv_ellipsoid_frame - the frame of the ellipsoid enclosure of a polynomial set
//
// priv_principal_axes: the orthonormal basis B (n, n) of the eigenvectors of Gall' Gall for the
// generator rows Gall (the left singular vectors of [-G, G] that CORA takes). priv_ellipsoid_frame:
// for the interval enclosure I of B' S, the center q = B center(I), the shape
// Q0 = B diag(rad(I)^2) B' and its pseudo-inverse B diag(1/rad(I)^2) B' (0 where rad is 0).
//
// Syntax:
//           Tensor B = priv_principal_axes(Gall);
//           EllipsoidFrame F = priv_ellipsoid_frame(B, I);
//
// Inputs:
//           Gall - the generator rows (h, n)
//           B - the orthonormal axes (n, n), one per column
//           I - the interval enclosure (n) of the set in the axes B
//
// Outputs:
//           B - the principal axes (n, n)
//           F - the center q (n), the shape Q0 (n, n) and its pseudo-inverse Q0_pinv (n, n)
//
// See also: PolyZonotope::ellipsoid, ConPolyZono::ellipsoid

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps that the ellipsoid of polyZonotope and conPolyZono share

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrix B diag(w) B' of the basis B (n, n) and the weights w (n).
Tensor aux_scaled(const Tensor &B, const std::vector<double> &w) {
    const Tensor W = Tensor::like(B, w, {int64_t(w.size()), 1}).diag();
    return B.matmul(W).matmul(B.matrix_transpose());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_principal_axes(const Tensor &Gall) {
    // 1. the eigenvectors of the Gram matrix of the generators
    return Gall.matrix_transpose().matmul(Gall).eigh().second;
}

EllipsoidFrame priv_ellipsoid_frame(const Tensor &B, const Interval &I) {
    // 1. the half-widths
    const std::vector<double> rad = I.half_width().data();
    std::vector<double> w(rad.size()), w_inv(rad.size(), 0.0);
    // 2. squared, and inverted where they are not 0
    for (std::size_t i = 0; i < rad.size(); ++i) {
        w[i] = rad[i] * rad[i];
        w_inv[i] = w[i] > 0.0 ? 1.0 / w[i] : 0.0;
    }
    // 3. the center in the coordinates, the shape and its pseudo-inverse
    return {B.matmul(I.center().expand_dims(-1)).squeeze(-1), aux_scaled(B, w),
            aux_scaled(B, w_inv)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
