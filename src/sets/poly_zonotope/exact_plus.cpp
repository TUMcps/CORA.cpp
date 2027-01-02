// exact_plus - the sum of two polynomial zonotopes that share their factors
//
// Equal identifiers are the same factor in both sets, so the dependency between the summands stays:
// a set and its negative with the same identifiers sum to {0}. The exponents of both sets are
// extended to the union of the identifiers and the generators join. The result is a subset of the
// Minkowski sum.
// Elements of two shapes broadcast as in plus.
//
// Syntax:
//           S = pZ.exact_plus(S2);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           S2 - a polynomial zonotope of dimension n
//
// Outputs:
//           S - the sum, a subset of plus: the generators of both sets over the union of the
//             identifiers, equal exponents added by the constructor; Error::dimension_mismatch if
//             the dimensions differ
//
// See also: plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <optional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::exact_plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (self.tensor_elements() && S.tensor_elements()) {
        return; // two shapes, which broadcast_shape checks
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::exact_plus(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. tensors of two shapes broadcast, each generator as a whole
    if (const std::optional<Shape> full = broadcast_shape(S)) {
        return with_tensor_shape(broadcasted(*full).exact_plus(S.broadcasted(*full)), *full);
    }

    // 2. both exponent matrices over the union of the identifiers
    const MergedIds ids = priv_merge_ids(id_, S.id_);
    // 3. exponents of this set
    Exponents E = priv_extend_exponents(E_, ids.position1, ids.id.size());
    // 4. exponents of the other set
    const Exponents E2 = priv_extend_exponents(S.E_, ids.position2, ids.id.size());
    // 5. both side by side
    E.insert(E.end(), E2.begin(), E2.end());
    // 6. the sum
    PolyZonotope sum(c_ + S.c_, Tensor::concat({G_, S.G_}, -2), Tensor::concat({GI_, S.GI_}, -2),
                     std::move(E), ids.id);
    // 7. with the shape of the set that holds tensors
    return with_shape_of(with_shape_of(std::move(sum), S), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
