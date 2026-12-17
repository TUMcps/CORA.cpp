// con_poly_zono - the constructors of a constrained polynomial zonotope, checked
//
//           cPZ = {c + sum_j a^E_j g_j + sum_k b_k gi_k | a_i, b_k in [-1, 1], A mu(a) = b}
//
// The set is a polynomial zonotope of c, G, E, GI and id and polynomial constraints A mu(a) = b on
// its dependent factors, stored as given. A constraint must be on the number of factors of the
// polynomial zonotope. The sets of other classes are converted by conversions.cpp.
//
// Syntax:
//           ConPolyZono cPZ(c, G, E, A, b, EC, GI, id);
//           ConPolyZono cPZ(poly, cons);
//           ConPolyZono cPZ(Z);
//           ConPolyZono cPZ(poly);
//           ConPolyZono cPZ(cz);
//           ConPolyZono cPZ(ell);
//           ConPolyZono cPZ(I);
//           ConPolyZono cPZ = ConPolyZono::empty(n);
//           ConPolyZono cPZ = ConPolyZono::origin(n);
//
// Inputs:
//           c - center (n)
//           G - dependent generators (h, n), one per row
//           E - exponents (h, p) of the dependent generators over the p factors
//           A - coefficients of the constraint monomials (m, q), one row per equation
//           b - right-hand sides of the constraints (m)
//           EC - exponents (q, p) of the q constraint monomials
//           GI - independent generators (r, n), one per row
//           id - identifiers of the p factors (p)
//           poly - a polynomial zonotope of dimension n
//           cons - the polynomial constraints on the p factors of poly
//             (Error::wrong_input_in_constructor if their number differs)
//           Z - a zonotope of dimension n, not a batch
//           cz - a constrained zonotope of dimension n, not a batch
//           ell - an ellipsoid of dimension n, single and not empty
//           I - an interval of dimension n, not empty and not an interval matrix
//           n - the dimension
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of the data, kept as given; the one of Z, cz
//             or I, whose generators are dependent on the identity exponents; the one of poly
//             without constraint; the empty set (the constraint 0 = 1); the set {0}
//
// See also: empty, origin, conversions

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@conPolyZono/conPolyZono.m
// CORA: contSet/@conPolyZono/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::ConPolyZono are wrong.
void aux_check_inputs(const PolyLevelSet &cons_, const PolyZonotope &poly_) {
    if (!(cons_.num_vars() == poly_.num_factors())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the constraint is on " + std::to_string(cons_.num_vars()) +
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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
