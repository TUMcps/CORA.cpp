// con_zonotope - the constructors of a constrained zonotope, checked
//
//           cz = {c + G x | |x|_inf <= 1, A x = b}
//
// The factors x lie in the unit box and satisfy the equalities A x = b: a zonotope cut by linear
// constraints. All entries are finite and share one batch shape; p = 0 gives a zonotope. The factor
// polytope F holds the constraints.
//
// Syntax:
//           ConZonotope cz(c, G);
//           ConZonotope cz(c, G, A, b);
//           ConZonotope cz(c, G, F);
//           ConZonotope cz(Z);
//           ConZonotope cz(I);
//           ConZonotope cz(P);
//           ConZonotope cz(bundle);
//           ConZonotope cz = ConZonotope::empty(n);
//           ConZonotope cz = ConZonotope::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           G - generators (batch..., m, n), one per row
//           A - constraint matrix (batch..., p, m)
//           b - constraint offset (batch..., p)
//           F - factor polytope {x | A x = b}, equalities only, of the batch shape of c
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           P - a bounded polytope of dimension n; with a method: conversions.cpp
//           bundle - a zonotope bundle of dimension n
//           n - the dimension
//
// Outputs:
//           cz - the constrained zonotope with center c, generators G and constraints A x = b (none
//             without A and b); of Z or I (without constraints); the one of P or
//             bundle; the empty set; the set {0}
//
// See also: empty, origin, conversions, Zonotope::Zonotope
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@conZonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv_check_data.h"
#include "sets/cont_set/private/priv_flat.h"

#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the factor polytope does not fit the center and the generators, if it does not.
void aux_check_polytope(const Tensor &c, const Tensor &G, const Polytope &F) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, text);
    };
    if (!F.is_h_rep() || F.A().shape()[F.A().ndim() - 2] != 0) {
        return fail("the factor polytope must be equalities A x = b only");
    }
    priv_check_data(c, G, F.Ae(), F.be());
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope::ConZonotope(Tensor c, Tensor G, Tensor A, Tensor b)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)),
      F_(factor_polytope_of(c_, G_, std::move(A), std::move(b))) {}

// the factor polytope as it is, checked against the center and the generators
ConZonotope::ConZonotope(Tensor c, Tensor G, Polytope F)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), F_(std::move(F)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_polytope(c_, G_, F_);
    }
}

ConZonotope ConZonotope::tensor(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b,
                                const Shape &shape) {
    // 1. the set of the vectors of the entries, which remembers the shape
    return with_tensor_shape(ConZonotope(priv_flat(c, shape), priv_flat(G, shape), A, b), shape);
}

ConZonotope ConZonotope::tensor(const Tensor &c, const Tensor &G, const Shape &shape) {
    // 1. the set of the vectors of the entries, which remembers the shape
    return with_tensor_shape(ConZonotope(priv_flat(c, shape), priv_flat(G, shape)), shape);
}

ConZonotope::ConZonotope(const Tensor &c, const Tensor &G)
    : ConZonotope(c, G, zeros_block(G, 0, G.shape()[G.ndim() - 2]),
                  zeros_block(G, 0, 1).squeeze(-1)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
