// priv - the block layouts of the constrained polynomial zonotope's operations
//
// See also: priv.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the block layouts of CORALean's ConPolyZono (genBlockDiag, the identifiers)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cont_set/poly_zonotope/private/priv.h"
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
    // one factor per generator
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
    }
    return E;
}

ConPolyZono priv_set(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                     PolyLevelSet cons) {
    const int64_t p = cons.num_vars();
    return {PolyZonotope(c, G, GI, std::move(E), priv_ids(p), detail::Verbatim{}), std::move(cons)};
}

Tensor priv_block_rows(const Tensor &A, const Tensor &B) {
    // A with zeros on the right, above zeros with B
    const int64_t h1 = A.shape()[0], n1 = A.shape()[1], h2 = B.shape()[0], n2 = B.shape()[1];
    const Tensor top = Tensor::concat({A, A.zeros_like({h1, n2})}, 1);
    return Tensor::concat({top, Tensor::concat({A.zeros_like({h2, n1}), B}, 1)}, 0);
}

Zonotope priv_box_zonotope(const Interval &I) {
    // the center, then the radius on the diagonal
    const Tensor c = (I.inf() + I.sup()) * 0.5;
    return {c, (I.sup() - c).maximum(c - I.inf()).expand_dims(-1).diag()};
}

Tensor priv_plus_zero(const Tensor &x) { return x + 0.0; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
