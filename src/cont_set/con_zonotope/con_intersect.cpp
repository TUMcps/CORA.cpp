// con_intersect - the points of a constrained zonotope whose image lies in another one
//
// The factors of both sets stay, each with its constraints, and one equality per dimension of cz2
// makes M x and the point agree.
//
// Syntax:
//           cZres = cz.con_intersect(cz2, M);
//
// Inputs:
//           cz2 - constrained zonotope (n2 dimensions)
//           M - the matrix (n2, n)
//
// Outputs:
//           cZres - exact: the set {x in cz | M x in cz2}
//
// See also: intersect, Zonotope::linear_map
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/conIntersect.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::con_intersect(const ConZonotope &cz2, const Tensor &M) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(M.ndim() >= 2 && M.shape().back() == dim() && M.shape()[M.ndim() - 2] == cz2.dim(),
               Error::dimension_mismatch, [&] {
                   return "con_intersect: M must be (" + std::to_string(cz2.dim()) + ", " +
                          std::to_string(dim()) + "), got the shape " + shape_text(M.shape());
               });
    // end of input checks ---

    // the agreement of M c + M G x with the second set
    const auto [Mc, MG] = Tensor::zonotope_linear_map(M, c_, G_);
    return priv_agreement(*this, cz2, Mc, MG);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
