// exact_plus - the sum of two constrained polynomial zonotopes over the same factors
//
// Both sets have the same identifiers and the same constraint. The centers add and the generators
// join on the shared factors, so the dependency between the summands stays; the constraint is the
// one of the first set. A second set with other identifiers or another constraint is refused.
//
// Syntax:
//           S = cPZ.exact_plus(cPZ2);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           cPZ2 - a constrained polynomial zonotope of dimension n with the same identifiers and
//             the same constraint (Error::dimension_mismatch for another dimension,
//             Error::wrong_value for other identifiers or another constraint)
//
// Outputs:
//           S - the sum
//
// See also: plus

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::exact_plus are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("exact_plus: the sets differ in dimension"));
    }
    if (!(S.ids() == self.ids())) {
        CORA_FAIL(
            Error::wrong_value,
            std::string("exact_plus: both sets need the same identifiers, in the same order"));
    }
}

/// Fails unless both sets have identical constraints; an algorithm that cannot go on fails, checks
/// or not.
void aux_require_same_constraints(const ConPolyZono &self, const ConPolyZono &S) {
    const ConPolyZono other(PolyZonotope(self.c(), self.generators(), self.independent_generators(),
                                         self.exponents(), self.ids(), detail::Verbatim{}),
                            S.constraints());
    if (!(other.isequal(self, 0.0))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("exact_plus: only defined for sets with identical constraints"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::exact_plus(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. only sets with identical constraints
    aux_require_same_constraints(*this, S);
    // 2. the exponents of both on the same factors, side by side
    Exponents E = exponents();
    // 3. append the exponents of the other set
    E.insert(E.end(), S.exponents().begin(), S.exponents().end());
    // 4. the sum: the centers add, the generators side by side
    return {PolyZonotope(c() + S.c(), Tensor::concat({generators(), S.generators()}, 0),
                         Tensor::concat({independent_generators(), S.independent_generators()}, 0),
                         std::move(E), ids(), detail::Verbatim{}),
            cons_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
