// plus - the Minkowski sum of a polynomial zonotope with a zonotope, an interval, a point or a set
//
// A zonotope, an interval or a point joins the independent part (a point moves the center). A
// polynomial zonotope adds its dependent generators on new factors: its identifiers are shifted
// above those of this set, so the exponents are block diagonal and the factors of the two sets are
// independent. exact_plus shares equal identifiers instead.
//
// Syntax:
//           S = pZ.plus(Z);
//           S = pZ.plus(I);
//           S = pZ.plus(v);
//           S = pZ.plus(S2);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n
//           v - a point (n)
//           S2 - a polynomial zonotope of dimension n
//
// Outputs:
//           S - the sum; Error::dimension_mismatch if the dimensions differ
//
// See also: exact_plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const Zonotope &Z) {
    // a single set of the dimension of this one
    if (!(Z.dim() == self.dim() && Z.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "plus: the zonotope must be a single set of the dimension " +
                      std::to_string(self.dim()));
    }
}

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tensor &v) {
    // a point moves the center
    if (!(v.ndim() == 1 && v.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the point must be a vector of the dimension " +
                                                 std::to_string(self.dim()));
    }
}

/// Raises if the inputs of PolyZonotope::plus are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::plus(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z);
    }

    // 1. the sum
    return {c_ + Z.center(),     G_, Tensor::concat({GI_, Z.generators()}, -2), E_, id_,
            detail::Normalized{}};
}

// An interval is a zonotope.
PolyZonotope PolyZonotope::plus(const Interval &I) const { return plus(I.zonotope()); }

PolyZonotope PolyZonotope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. the sum
    return {c_ + v, G_, GI_, E_, id_, detail::Normalized{}};
}

PolyZonotope PolyZonotope::plus(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the factors of S get the identifiers above those of this set, as blkdiag of the exponents
    const int64_t shift = id_.empty() ? 0 : *std::max_element(id_.begin(), id_.end());
    // 2. identifiers
    std::vector<int64_t> id = id_;
    // 3. shifted identifiers of the other set
    for (const int64_t v : S.id_) {
        id.push_back(shift + v);
    }
    // 4. the exponents of this set, then of S, each over all identifiers (0 for those of the other)
    Exponents E;
    // 5. exponents of this set
    for (const std::vector<int> &col : E_) {
        std::vector<int> c = col;
        c.resize(id.size(), 0);
        E.push_back(std::move(c));
    }
    // 6. exponents of the other set
    for (const std::vector<int> &col : S.E_) {
        std::vector<int> c(id_.size(), 0);
        c.insert(c.end(), col.begin(), col.end());
        E.push_back(std::move(c));
    }
    // 7. the generators side by side, the exponents of the two sets stay distinct
    return {c_ + S.c_,
            Tensor::concat({G_, S.G_}, -2),
            Tensor::concat({GI_, S.GI_}, -2),
            std::move(E),
            std::move(id),
            detail::Normalized{}};
}

Set PolyZonotope::translate_impl(const Tensor &v) const { return plus(v); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
