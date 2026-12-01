// con_zonotope - the constructors of a constrained zonotope, checked, as CORA's conZonotope
//
// All entries are finite and share one batch shape.
//
// Syntax:
//           ConZonotope cz(c, G);   ConZonotope cz(c, G, A, b);   ConZonotope cz(c, G, F);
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

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@interval/conZonotope.m
// CORA: contSet/@zonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/con_zonotope/private/priv_finite.h"
#include "cont_set/con_zonotope/private/priv_refusal.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the factor polytope does not fit the center and the generators, if it does not.
detail::Refusal aux_polytope_refusal(const Tensor &c, const Tensor &G, const Polytope &F) {
    const auto fail = [](const std::string &text) {
        return detail::Refusal(
            std::pair{Error::wrong_input_in_constructor, "ConZonotope: " + text});
    };
    if (!F.is_h_rep() || F.A().shape()[F.A().ndim() - 2] != 0)
        return fail("the factor polytope must be equalities A x = b only");
    return priv_refusal(c, G, F.Ae(), F.be());
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope::ConZonotope(Tensor c, Tensor G, Tensor A, Tensor b)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)),
      F_(factor_polytope_of(c_, G_, std::move(A), std::move(b))) {}

// the factor polytope as it is, checked against the center and the generators
ConZonotope::ConZonotope(Tensor c, Tensor G, Polytope F)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), F_(std::move(F)) {
    detail::Entry entry;
    const detail::Refusal refusal = entry.check() ? aux_polytope_refusal(c_, G_, F_) : std::nullopt;
    CORA_CHECK(!refusal, refusal->first, [&] { return refusal->second; });
}

ConZonotope::ConZonotope(const Tensor &c, const Tensor &G)
    : ConZonotope(c, G, zeros_block(G, 0, G.shape()[G.ndim() - 2]),
                  zeros_block(G, 0, 1).squeeze(-1)) {}

ConZonotope::ConZonotope(const Zonotope &Z) : ConZonotope(Z.center(), Z.generators()) {}

ConZonotope ConZonotope::from_matrix(const Tensor &Z, const std::optional<Tensor> &A,
                                     const std::optional<Tensor> &b) {
    detail::Entry entry;
    CORA_CHECK(
        Z.defined() && Z.ndim() >= 2 && Z.shape().back() >= 1, Error::wrong_input_in_constructor,
        [] { return std::string("ConZonotope: Z = [c G] needs at least the center column"); });
    CORA_CHECK(A.has_value() == b.has_value(), Error::wrong_input_in_constructor, [] {
        return std::string("ConZonotope: give the constraint matrix and the offset together");
    });
    const Tensor c = Z.slice(-1, 0, 1).squeeze(-1), G = Z.slice(-1, 1, Z.shape().back());
    // the stored parts keep the batch shape of the center
    if (A) return {c, G.matrix_transpose(), *A, *b};
    return {c, G.matrix_transpose()};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
