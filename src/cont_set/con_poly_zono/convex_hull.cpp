// convex_hull - a constrained polynomial zonotope that contains the convex hull of two
//
// Both sets are made dependent and combined by linear_combination into a set X. The hull is n + 1
// copies of X, each on its own factors, weighted by 1 + w_j with w_j in [-1, 1] and the constraint
// sum_j w_j = 1 - (n + 1): the convex combinations of n + 1 points of X. The center is the (n + 1)
// fold of the center of X, summed from the last copy; the generators are the center of X once per
// weight, then the generators of X twice per copy, the second time times the weight.
//
// Syntax:
//           S = cPZ.convex_hull(cPZ2);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           cPZ2 - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           S - a set that contains the convex hull; Error::dimension_mismatch if the dimensions
//             differ
//
// See also: linear_combination

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exponents of convHullSingle: column i < a is weight i alone; block 2 and 3 hold copy j of
/// the columns E on factors j p ... j p + p - 1, block 3 also on weight j.
Exponents aux_exponents(const Exponents &E, int64_t p, int64_t a) {
    const int64_t h = int64_t(E.size()), rows = a * p + a;
    Exponents out(std::size_t(a + 2 * a * h), std::vector<int>(std::size_t(rows), 0));
    for (int64_t i = 0; i < a; ++i) {
        out[std::size_t(i)][std::size_t(a * p + i)] = 1;
    }
    for (int64_t j = 0; j < a; ++j) {
        for (int64_t l = 0; l < h; ++l) {
            for (int64_t k = 0; k < p; ++k) {
                const int e = E[std::size_t(l)][std::size_t(k)];
                out[std::size_t(a + j * h + l)][std::size_t(j * p + k)] = e;
                out[std::size_t(a + a * h + j * h + l)][std::size_t(j * p + k)] = e;
            }
        }
    }
    // the weight of copy j on the third block
    for (int64_t j = 0; j < a; ++j) {
        for (int64_t l = 0; l < h; ++l) {
            out[std::size_t(a + a * h + j * h + l)][std::size_t(a * p + j)] = 1;
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::convex_hull are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("convex_hull: the sets differ in dimension"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::convex_hull(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. both sets over a common set of factors, linearly combined
    const ConPolyZono X = dependent().linear_combination(S.dependent());
    // 2. dimension and numbers of factors
    const int64_t a = dim() + 1, p = int64_t(X.ids().size()), n = dim();
    // 3. the center: as many copies as there are, summed from the last
    Tensor c = X.c().zeros_like();
    // 4. sum the copies
    for (int64_t j = 0; j < a; ++j) {
        c = X.c() + c;
    }
    // 5. the rows of the centers, one per copy
    std::vector<Tensor> rows(std::size_t(a), X.c().expand_dims(0));
    // 6. the generators, twice per copy
    for (int64_t j = 0; j < 2 * a; ++j) {
        rows.push_back(X.generators());
    }
    // 7. the constraint on the weights of the copies
    const PolyLevelSet row(c.ones_like({1, a}), c.full_like({1}, double(1 - a)),
                           priv_identity_exponents(a), a);
    // 8. the hull: the copies with their constraints and the weights
    return priv_set(c, Tensor::concat(rows, 0), c.zeros_like({0, n}),
                    aux_exponents(X.exponents(), p, a), X.cons_.copies(a).cart_prod(row));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
