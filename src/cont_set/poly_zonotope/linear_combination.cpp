// linear_combination - the polynomial zonotope of all (1 + t)/2 x + (1 - t)/2 y
//
// The segments between the points of two sets, x in pZ and y in S2, t in [-1, 1]. The factors of
// the sets stand side by side, independent of each other, with the identifiers 1, 2, ..., and one
// new factor t is last. The dependent generators are half of those of each set (pZ at t^0 and t^1,
// S2 at t^0 and -t^1) and the half-difference of the centers at t; the center is the midpoint. The
// independent generators pair up as the zonotope enclosure does: the half-sums, then the
// half-differences, the surplus of the longer block copied. Nothing is merged and no zero generator
// is dropped, which changes the generators but not the set (docs/cora-differences.md). A zonotope
// or an interval is converted to a polynomial zonotope first.
//
// Syntax:
//           lc = pZ.linear_combination(S2);
//           lc = pZ.linear_combination(Z);
//           lc = pZ.linear_combination(I);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           S2 - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n
//
// Outputs:
//           lc - the combination, with p1 + p2 + 1 factors for the p1 of pZ and the p2 of the other
//             set; Error::dimension_mismatch if the dimensions differ
//
// See also: enclose, exact_plus

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The generators of the linear combination: half of every generator, the second set's negated in
/// the block that carries t, and the half-difference of the centers.
Tensor aux_generators(const PolyZonotope &A, const PolyZonotope &S) {
    const Tensor G1 = A.generators() * 0.5, G2 = S.generators() * 0.5;
    const Tensor halved = (A.center() - S.center()) * 0.5;
    // the negation as 0 - b: a zero generator stays +0, as the oracle's reply (it has no -0)
    return Tensor::concat({G1, G2, G1, G2.zeros_like() - G2, halved.expand_dims(-2)}, -2);
}

/// The identifiers 1, ..., count.
std::vector<int64_t> aux_identifiers(std::size_t count) {
    std::vector<int64_t> id(count);
    std::iota(id.begin(), id.end(), int64_t(1));
    return id;
}

/// The exponents: the factors of the sets side by side, t last; t is 0 in the first block, 1 in the
/// second, and the last column is the half-difference of the centers, at t.
Exponents aux_exponents(const PolyZonotope &A, const PolyZonotope &S) {
    const std::size_t p1 = A.ids().size(), p2 = S.ids().size(), p = p1 + p2 + 1;
    Exponents E;
    const auto column = [&](const std::vector<int> &e1, const std::vector<int> &e2, int t) {
        std::vector<int> col(p, 0);
        std::copy(e1.begin(), e1.end(), col.begin());
        std::copy(e2.begin(), e2.end(), col.begin() + std::ptrdiff_t(p1));
        col[p - 1] = t;
        return col;
    };
    const std::vector<int> none1(p1, 0), none2(p2, 0);
    for (int t = 0; t < 2; ++t) {
        for (int64_t j = 0; j < A.num_dependent(); ++j) {
            E.push_back(column(A.exponents()[std::size_t(j)], none2, t));
        }
        for (int64_t j = 0; j < S.num_dependent(); ++j) {
            E.push_back(column(none1, S.exponents()[std::size_t(j)], t));
        }
    }
    E.push_back(column(none1, none2, 1));
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::linear_combination are wrong.
void aux_check_inputs(const PolyZonotope &self, const PolyZonotope &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "linear_combination: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::linear_combination(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the generators
    const Tensor G = aux_generators(*this, S);
    // 2. the exponents
    Exponents E = aux_exponents(*this, S);
    // 3. the identifiers 1, 2, ...
    std::vector<int64_t> id = aux_identifiers(id_.size() + S.id_.size() + 1);
    // 4. the set
    return {(c_ + S.c_) * 0.5, G, priv_pair_independent(GI_, S.GI_), std::move(E), std::move(id),
            detail::Verbatim{}};
}

PolyZonotope PolyZonotope::linear_combination(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;

    // 1. via polynomial zonotope
    return linear_combination(PolyZonotope(Z));
}

PolyZonotope PolyZonotope::linear_combination(const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. via polynomial zonotope
    return linear_combination(PolyZonotope(I));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
