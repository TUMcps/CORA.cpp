// enclose - a constrained zonotope that encloses a set and its image under an affine map
//
// The second set is a linear image of the first: its constraints are those of cz on the common
// factors. The enclosure has the center (c + c2)/2, the generators (G + G2)/2 and (G - G2)/2 of the
// common factors, then (c - c2)/2 and the extra generators of the longer set. The constraints are
// those of cz on the first factors and none on the new ones. A second set that is no image of cz
// (different constraints, or a constraint on an extra factor) is Error::special_error.
//
// Syntax:
//           cZres = cz.enclose(cz2);
//           cZres = cz.enclose(M, S);
//           cZres = cz.enclose(M, t);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           cz2 - the second set, a linear image of cz, of dimension n
//           M - matrix of the map (n2, n)
//           S - constrained zonotope; the second set is M cz + S
//           t - point (n2); the second set is M cz + t
//
// Outputs:
//           cZres - the constrained zonotope that contains cz and the second set
//
// Guarantee: outer
//
// See also: convex_hull, Zonotope::enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why cz2 is not an image of cz, if it is not: the constraints must agree on the common factors,
/// and the factors that only the longer set has must not appear in its constraints (CORA drops
/// them, which would not enclose).
std::string aux_problem(const ConZonotope &cz, const ConZonotope &cz2) {
    const int64_t g1 = cz.nr_generators(), g2 = cz2.nr_generators();
    const int64_t g = std::min(g1, g2), p = cz.A().shape()[cz.A().ndim() - 2];
    const int64_t p2 = cz2.A().shape()[cz2.A().ndim() - 2];
    const std::string image =
        "enclose: only valid if the second set is a linear image of the first";
    if (p != p2) {
        return image;
    }
    if (p == 0) {
        return "";
    }
    const Tensor A1 = cz.A().slice(-1, 0, g), A2 = cz2.A().slice(-1, 0, g);
    const double eps = machine_eps(cz.c().dtype());
    if ((A1 - A2).abs().max().item() > eps || (cz.b() - cz2.b()).abs().max().item() > eps) {
        return image;
    }
    // the longer set's constraints beyond the common factors
    const ConZonotope &longer = g2 <= g1 ? cz : cz2;
    const Tensor rest = longer.A().slice(-1, g, longer.A().shape().back());
    if (rest.shape().back() > 0 && rest.abs().max().item() > 0) {
        return "enclose: the constraints of the longer set use factors that the other lacks";
    }
    return "";
}

/// Fails if the second set is refused: another dimension, or no image of the first set.
void aux_require_enclosable(const ConZonotope &cz, const ConZonotope &cz2) {
    if (cz2.dim() != cz.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(cz.dim()) + " and " +
                                                 std::to_string(cz2.dim()));
    }
    const std::string problem = aux_problem(cz, cz2);
    if (problem.empty()) {
        return;
    }
    CORA_FAIL(Error::special_error, problem);
}

/// The enclosure: the zonotope part is that of Zonotope::enclose, the constraints those of the
/// set with fewer generators (they agree on the common factors), padded with zeros.
ConZonotope aux_enclosure(const ConZonotope &cz, const ConZonotope &cz2) {
    aux_require_enclosable(cz, cz2);
    const Zonotope Z =
        Zonotope(cz.c(), cz.generators()).enclose(Zonotope(cz2.c(), cz2.generators()));
    const ConZonotope &shorter = cz2.nr_generators() <= cz.nr_generators() ? cz2 : cz;
    // CORA keeps the offsets of the first set; the new factors are free
    const Polytope E = Polytope::equalities(shorter.A(), cz.b());
    const Polytope F = E.lift(Z.nr_generators());
    return {Z.center(), Z.generators(), F};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::enclose are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &M, const ConZonotope &S) {
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim() && M.shape()[M.ndim() - 2] == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "M must be (" + std::to_string(S.dim()) + ", " +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 shape_text(M.shape()));
    }
}

/// Raises if the inputs of ConZonotope::enclose are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &M, const Tensor &t) {
    if (!(M.ndim() >= 2 && M.shape().back() == self.dim() &&
          is_vector(t, M.shape()[M.ndim() - 2]))) {
        CORA_FAIL(Error::dimension_mismatch, "M must be (k, " + std::to_string(self.dim()) +
                                                 ") and t a vector (k), got the shapes " +
                                                 shape_text(M.shape()) + " and " +
                                                 shape_text(t.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Same constraints --------------------------------------------------------------------------------

ConZonotope ConZonotope::enclose(const ConZonotope &cz2) const {
    // check inputs
    InputChecks checks;

    // 1. the enclosure
    return aux_enclosure(*this, cz2);
}


// Linear image ------------------------------------------------------------------------------------

ConZonotope ConZonotope::enclose(const Tensor &M, const ConZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, S);
    }

    // 1. the second set is M this + S
    const ConZonotope image = priv_minkowski_sum(priv_affine_image(*this, M, std::nullopt), S);

    // 2. the enclosure
    return aux_enclosure(*this, image);
}

ConZonotope ConZonotope::enclose(const Tensor &M, const Tensor &t) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, t);
    }

    // 1. the image
    const ConZonotope image = priv_affine_image(*this, M, t);

    // 2. the enclosure
    return aux_enclosure(*this, image);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
