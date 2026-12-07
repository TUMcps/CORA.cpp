// con_zonotope - the constructors of a constrained zonotope, checked, as CORA's conZonotope
//
// All entries are finite and share one batch shape.
//
// Syntax:
//           ConZonotope cz(c, G);
//           ConZonotope cz(c, G, A, b);
//           ConZonotope cz(c, G, F);
//           ConZonotope cz(Z);
//           ConZonotope cz = ConZonotope::from_matrix(Zfull, A, b);
//
// Inputs:
//           c - center (..., n)
//           G - generators (..., m, n), one per row
//           A - constraint matrix (..., p, m)
//           b - constraint offset (..., p)
//           F - factor polytope {x | A x = b}
//
// Outputs:
//           cz - the set {c + G x | |x|_inf <= 1, A x = b}; no constraints give p = 0
//
// See also: empty, Zonotope::Zonotope
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@interval/conZonotope.m
// CORA: contSet/@zonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/con_zonotope/private/priv_check_data.h"
#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the factor polytope does not fit the center and the generators, if it does not.
void aux_check_polytope(const Tensor &c, const Tensor &G, const Polytope &F) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, "ConZonotope: " + text);
    };
    if (!F.is_h_rep() || F.A().shape()[F.A().ndim() - 2] != 0) {
        return fail("the factor polytope must be equalities A x = b only");
    }
    priv_check_data(c, G, F.Ae(), F.be());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::from_matrix are wrong.
void aux_check_inputs(const Tensor &Z, const std::optional<Tensor> &A,
                      const std::optional<Tensor> &b) {
    if (!(Z.defined() && Z.ndim() >= 2 && Z.shape().back() >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("ConZonotope: Z = [c G] needs at least the center column"));
    }
    if (!(A.has_value() == b.has_value())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("ConZonotope: give the constraint matrix and the offset together"));
    }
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

ConZonotope::ConZonotope(const Tensor &c, const Tensor &G)
    : ConZonotope(c, G, zeros_block(G, 0, G.shape()[G.ndim() - 2]),
                  zeros_block(G, 0, 1).squeeze(-1)) {}

ConZonotope::ConZonotope(const Zonotope &Z) : ConZonotope(Z.center(), Z.generators()) {}

ConZonotope ConZonotope::from_matrix(const Tensor &Z, const std::optional<Tensor> &A,
                                     const std::optional<Tensor> &b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, A, b);
    }

    // 1. center and generators
    const Tensor c = Z.slice(-1, 0, 1).squeeze(-1), G = Z.slice(-1, 1, Z.shape().back());
    // 2. the stored parts keep the batch shape of the center
    if (A) {
        return {c, G.matrix_transpose(), *A, *b};
    }
    // 3. the set
    return {c, G.matrix_transpose()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
