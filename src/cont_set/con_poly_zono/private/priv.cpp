// priv - the block layouts of the constrained polynomial zonotope's operations
//
// See also: priv.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       25-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: the block layouts of CORALean's ConPolyZono (genBlockDiag, the identifiers)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Exponents priv_identity_exponents(int64_t h) {
    // 1. a zero exponent matrix of h factors on h generators
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    // 2. the diagonal: generator j has the factor j to the power 1
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
    }
    // 3. the exponents
    return E;
}

ConPolyZono priv_set(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                     PolyLevelSet cons) {
    // 1. the number p of factors of the constraints
    const int64_t p = cons.num_vars();
    // 2. the polynomial zonotope on new identifiers, stored as given, with the constraints
    return {PolyZonotope(c, G, GI, std::move(E), PolyZonotope::fresh_ids(p), detail::Verbatim{}),
            std::move(cons)};
}

Tensor priv_block_rows(const Tensor &A, const Tensor &B) {
    // 1. the sizes (h1, n1) of A and (h2, n2) of B
    const int64_t h1 = A.shape()[0], n1 = A.shape()[1], h2 = B.shape()[0], n2 = B.shape()[1];
    // 2. the top rows: A with zeros on the right
    const Tensor top = Tensor::concat({A, A.zeros_like({h1, n2})}, 1);
    // 3. the top rows above the bottom rows: zeros with B
    return Tensor::concat({top, Tensor::concat({A.zeros_like({h2, n1}), B}, 1)}, 0);
}

Zonotope priv_box_zonotope(const Interval &I) {
    // 1. the center (inf + sup) / 2
    const Tensor c = (I.inf() + I.sup()) * 0.5;
    // 2. one generator per side, the radius max(sup - c, c - inf) on the diagonal
    return {c, (I.sup() - c).maximum(c - I.inf()).expand_dims(-1).diag()};
}

Tensor priv_plus_zero(const Tensor &x) { return x + 0.0; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
