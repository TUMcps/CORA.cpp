// enclose - a polynomial zonotope that contains the segments between the points of two sets
//
// The result is the set of the points
//
//           (1 + t)/2 x + (1 - t)/2 y,   t in [-1, 1]
//
// for x in pZ and y in S. If both sets have the same factors and exponents, x and y take the same
// factor values: the generators (G + G2)/2 and (G - G2)/2 and the vector (c - c2)/2 stand on the
// new factor t. Otherwise the identifiers are merged, each generator of [c, G] of pZ is taken at
// t^0 and t^1, those of S at t^0 and -t^1, and the constants join the center. The independent
// generators are those of the enclosure of the two independent parts as zonotopes. The new factor
// has an identifier above those of both sets.
//
// Syntax:
//           E = pZ.enclose(S);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           S - a polynomial zonotope of dimension n
//
// Outputs:
//           E - the polynomial zonotope that contains the segments; Error::dimension_mismatch if
//             the dimensions differ
//
// See also: convex_hull, linear_combination

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The independent generators of the enclosure of the independent parts, as two zonotopes.
Tensor aux_independent(const PolyZonotope &A, const PolyZonotope &B) {
    const Tensor zero = A.center().zeros_like();
    const Zonotope Z1(zero, A.independent_generators()), Z2(zero, B.independent_generators());
    return Z1.enclose(Z2).generators();
}

/// The set with the independent generators of the zonotope enclosure, the zero column
/// of the center difference included (the constructor drops it).
PolyZonotope aux_keep_independent(const PolyZonotope &body, const Tensor &GI) {
    return {body.center(), body.generators(), GI, body.exponents(), body.ids(), detail::Verbatim{}};
}

/// The matrix of columns with zeros below the p rows of E.
Exponents aux_with_row(const Exponents &E, int value, std::size_t count) {
    Exponents out;
    for (std::size_t j = 0; j < count; ++j) {
        std::vector<int> col = E[j];
        col.push_back(value);
        out.push_back(std::move(col));
    }
    return out;
}


// Steps -------------------------------------------------------------------------------------------

/// The identifier of the new factor: one above the largest identifier of the two sets.
int64_t aux_new_id(const std::vector<int64_t> &id1, const std::vector<int64_t> &id2) {
    if (id1.empty() && id2.empty()) {
        return 1;
    }
    return std::max(id1.empty() ? 0 : *std::max_element(id1.begin(), id1.end()),
                    id2.empty() ? 0 : *std::max_element(id2.begin(), id2.end())) +
           1;
}

/// The enclosure of two sets over the same factors: the points at t = 0 and 1, and the difference
/// of the centers.
PolyZonotope aux_enclose_same_factors(const PolyZonotope &A, const PolyZonotope &B, int64_t new_id,
                                      const Tensor &GI) {
    const Tensor G = Tensor::concat({A.generators() * 0.5 + B.generators() * 0.5,
                                     A.generators() * 0.5 - B.generators() * 0.5,
                                     ((A.center() - B.center()) * 0.5).expand_dims(0)},
                                    -2);
    const auto h = std::size_t(A.num_dependent());
    Exponents E = aux_with_row(A.exponents(), 0, h);
    for (const std::vector<int> &col : aux_with_row(A.exponents(), 1, h)) {
        E.push_back(col);
    }
    std::vector<int> last(A.ids().size() + 1, 0);
    last.back() = 1;
    E.push_back(std::move(last));
    std::vector<int64_t> id = A.ids();
    id.push_back(new_id);
    const PolyZonotope body((A.center() + B.center()) * 0.5, G, GI, std::move(E), std::move(id));
    return aux_keep_independent(body, GI);
}

/// The enclosure over different factors: [c, G] of each set on t = 0 and t = 1, over the union of
/// the identifiers.
PolyZonotope aux_enclose_other_factors(const PolyZonotope &A, const PolyZonotope &B, int64_t new_id,
                                       const Tensor &GI) {
    const MergedIds ids = priv_merge_ids(A.ids(), B.ids());
    const std::size_t p = ids.id.size();
    Exponents E1 = priv_extend_exponents(A.exponents(), ids.position1, p);
    Exponents E2 = priv_extend_exponents(B.exponents(), ids.position2, p);
    E1.insert(E1.begin(), std::vector<int>(p, 0));
    E2.insert(E2.begin(), std::vector<int>(p, 0));
    const Tensor G1 = Tensor::concat({A.center().expand_dims(0), A.generators()}, -2),
                 G2 = Tensor::concat({B.center().expand_dims(0), B.generators()}, -2);
    const Tensor G = Tensor::concat({G1, G1, G2, G2 * -1.0}, -2) * 0.5;
    // the exponents of the four copies of the generators
    Exponents E = aux_with_row(E1, 0, E1.size());
    for (const std::vector<int> &col : aux_with_row(E1, 1, E1.size())) {
        E.push_back(col);
    }
    for (const std::vector<int> &col : aux_with_row(E2, 0, E2.size())) {
        E.push_back(col);
    }
    for (const std::vector<int> &col : aux_with_row(E2, 1, E2.size())) {
        E.push_back(col);
    }
    std::vector<int64_t> id = ids.id;
    id.push_back(new_id);
    return aux_keep_independent(
        priv_fold_constants({A.center().zeros_like(), G, GI, std::move(E), std::move(id)}), GI);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::enclose are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "enclose: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::enclose(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the identifier of the new factor
    const int64_t new_id = aux_new_id(id_, S.id_);
    // 2. the independent generators
    const Tensor GI = aux_independent(*this, S);
    // 3. the same factors: a line segment between the two sets
    if (id_ == S.id_ && E_ == S.E_) {
        return aux_enclose_same_factors(*this, S, new_id, GI);
    }
    // 4. other factors: over the union of the identifiers
    return aux_enclose_other_factors(*this, S, new_id, GI);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
