// con_poly_zono - the constructors of the constrained polynomial zonotope
//
// The set composes a PolyZonotope (c, G, E, GI, id) and a PolyLevelSet (A, b, EC), stored as given
// (CORA's constructor keeps its arguments too). The conversions follow CORALean: a zonotope keeps
// its generators as dependent ones on identity exponents, a constrained zonotope its rows A x = b
// on the identity monomials, a box goes through its zonotope (CORALean's Interval.zonotope, one
// generator per side). Also: origin, empty, zonotope, isequal, representsa, display.
//
// Syntax:
//           ConPolyZono cPZ(c, G, E, A, b, EC, GI, id);
//           ConPolyZono cPZ(Z);
//
// Inputs:
//           c - (n)
//           G - (h, n)
//           E, EC - exponents
//           A - (m, q)
//           b - (m)
//           GI - (r, n)
//           id - (p)
//
// Outputs:
//           cPZ - the constrained polynomial zonotope
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@conPolyZono/conPolyZono.m
// CORA: contSet/@conPolyZono/origin.m
// CORA: contSet/@conPolyZono/empty.m
// CORA: contSet/@conPolyZono/isequal.m
// CORA: contSet/@conPolyZono/representsa_.m
// CORA: contSet/@conPolyZono/zonotope.m
// CORA: contSet/@conPolyZono/polyZonotope.m
// CORA: contSet/@conPolyZono/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_single are wrong.
void aux_check_inputs(const Tensor &center, const char *what) {
    if (!(center.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(what) + ": a ConPolyZono is a single set, not a batch");
    }
}

/// A single set of the class `what` (its center (n)): a batch is refused.
void aux_single(const Tensor &center, const char *what) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(center, what);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::ConPolyZono are wrong.
void aux_check_inputs(const PolyLevelSet &cons_, const PolyZonotope &poly_) {
    if (!(cons_.num_vars() == poly_.num_factors())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "ConPolyZono: the constraint is on " + std::to_string(cons_.num_vars()) +
                      " factors, the set has " + std::to_string(poly_.num_factors()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono::ConPolyZono(Tensor c, Tensor G, Exponents E, Tensor A, Tensor b, Exponents EC,
                         Tensor GI, const std::vector<int64_t> &id)
    : ConPolyZono(PolyZonotope(std::move(c), std::move(G), std::move(GI), std::move(E), id,
                               detail::Verbatim{}),
                  PolyLevelSet(std::move(A), std::move(b), std::move(EC), int64_t(id.size()))) {}

ConPolyZono::ConPolyZono(PolyZonotope poly, PolyLevelSet cons)
    : ContSet(kClassId), poly_(std::move(poly)), cons_(std::move(cons)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(cons_, poly_);
    }
}

// a zonotope: its generators dependent, the identity exponents, no constraint
ConPolyZono::ConPolyZono(const Zonotope &Z)
    : ConPolyZono(priv_set(Z.center(), Z.generators(), Z.center().zeros_like({0, Z.dim()}),
                           priv_identity_exponents(Z.nr_generators()),
                           PolyLevelSet::none(Z.center(), Z.nr_generators()))) {
    // 1. a single set, not a batch
    aux_single(Z.center(), "Zonotope");
}

ConPolyZono::ConPolyZono(const PolyZonotope &poly)
    : ConPolyZono(poly, PolyLevelSet::none(poly.center(), poly.num_factors())) {}

// a constrained zonotope: the rows A x = b on the identity monomials (b + 0, as CORALean's be - 0)
ConPolyZono::ConPolyZono(const ConZonotope &cz)
    : ConPolyZono(priv_set(cz.c(), cz.generators(), cz.c().zeros_like({0, cz.dim()}),
                           priv_identity_exponents(cz.generators().shape()[0]),
                           PolyLevelSet(cz.A(), priv_plus_zero(cz.b()),
                                        priv_identity_exponents(cz.generators().shape()[0]),
                                        cz.generators().shape()[0]))) {
    // 1. a single set, not a batch
    aux_single(cz.c(), "ConZonotope");
}

ConPolyZono::ConPolyZono(const Interval &I) : ConPolyZono(priv_box_zonotope(I)) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
