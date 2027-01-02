// matmul - the product of a matrix zonotope with a matrix zonotope or a zonotope
//
// The inner dimensions agree and the batches are equal. The product P has the center C_A C_B and
// the generators G_A(i) C_B, C_A G_B(j) and G_A(i) G_B(j) (j the fastest index); listed in another
// order they give the same set. The product with a zonotope has the generators C_A G, G_i c and
// G_i g_j (i the fastest index). A 1 x 1 matrix zonotope as a scalar factor is refused
// (Error::not_supported). Matrices and numbers are linear_map, matmul_right and the scalar product.
//
// Syntax:
//           Zonotope P = A.matmul(B);
//           Zonotope Z2 = A.matmul(Z);
//           Zonotope P = A * B;
//
// Inputs:
//           A - a matrix zonotope with center C_A (batch..., r, k) and generators G_A (batch..., h,
//             r, k)
//           B - a matrix zonotope with k rows
//           Z - a zonotope of dimension k
//
// Outputs:
//           P - the enclosure of {M_A M_B}
//           Z2 - the zonotope with the center C_A c, an enclosure of A Z
//
// See also: linear_map, matmul_right, mat_exp::matrix_power

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

bool aux_scalar(const Zonotope &A) { return A.elem_shape() == Shape{1, 1}; }

/// A B of two matrix zonotopes.
Zonotope aux_of_matrices(const Tensor &C, const Tensor &G, const Tensor &BC, const Tensor &BG) {
    const int64_t both = G.size(-3) * BG.size(-3), rows = C.size(-2), cols = BC.size(-1);
    // G_A(i) C_B, then C_A G_B(j), then every G_A(i) G_B(j) with j fastest
    const Tensor on_center = G.matmul(BC.expand_dims(-3));
    const Tensor of_center = C.expand_dims(-3).matmul(BG);
    const Tensor crossed = G.expand_dims(-3).matmul(BG.expand_dims(-4));
    const Tensor cross = crossed.reshape(priv_replace_tail(crossed, 4, {both, rows, cols}));
    return Zonotope::matrix(C.matmul(BC), Tensor::concat({on_center, of_center, cross}, -3));
}

/// A z of a matrix zonotope and a vector zonotope (c, g).
Zonotope aux_of_vectors(const Tensor &C, const Tensor &G, const Tensor &c, const Tensor &g) {
    const int64_t h = G.size(-3), k = g.size(-2), rows = C.size(-2);
    const Tensor column = c.expand_dims(-1); // (..., n, 1)
    // G_i c as the rows (..., h, r)
    const Tensor on_center = G.matmul(column.expand_dims(-3)).squeeze(-1);
    // G_i g_j as the rows (..., k h, r), the generators of A varying fastest
    const Tensor each_g = g.expand_dims(-1).expand_dims(-3);
    const Tensor on_generators = G.expand_dims(-4).matmul(each_g).squeeze(-1);
    const Tensor mixed = on_generators.reshape(priv_replace_tail(on_generators, 3, {k * h, rows}));
    // C g as the rows g C' (the same products); an empty part is left out (not every backend)
    std::vector<Tensor> rows_of_g{g.matmul(C.matrix_transpose())};
    for (const Tensor &part : {on_center, mixed}) {
        if (part.size(-2) > 0) {
            rows_of_g.push_back(part);
        }
    }
    return {C.matmul(column).squeeze(-1), Tensor::concat(rows_of_g, -2)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the factors are no matrix zonotope times a matrix or vector zonotope, or their inner
/// dimensions or batches differ.
void aux_check_inputs(const Zonotope &self, const Zonotope &B) {
    if (!(self.elem_rank() == 2 && B.elem_rank() <= 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a matrix zonotope times a matrix or a vector zonotope"));
    }

    // the inner dimensions, the scalar expansion of a 1 x 1 factor, and the batches
    const Tensor &c = self.center();
    const int64_t inner = B.elem_rank() == 2 ? B.center().size(-2) : B.center().size(-1);
    if (!(c.size(-1) == inner || aux_scalar(self) || (B.elem_rank() == 2 && aux_scalar(B)))) {
        CORA_FAIL(Error::dimension_mismatch, "the inner dimensions differ, " +
                                                 shape_text(c.shape()) + " times " +
                                                 shape_text(B.center().shape()));
    }
    if (!(c.size(-1) == inner)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a 1 x 1 matrix zonotope as a scalar factor is not supported"));
    }
    if (!(self.batch_shape() == B.batch_shape())) {
        CORA_FAIL(Error::dimension_mismatch, "the batches differ, " + shape_text(c.shape()) +
                                                 " and " + shape_text(B.center().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::matmul(const Zonotope &B) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, B);
    }

    // 1. product with matrices, or with vectors
    return priv_untied(B.elem_rank() == 2 ? aux_of_matrices(c_, G_, B.center(), B.generators())
                                          : aux_of_vectors(c_, G_, B.center(), B.generators()),
                       has_ids() || B.has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
