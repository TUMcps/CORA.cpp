// cut - a constrained zonotope cut by a polytope, with the rows kept as rows on the factors
//
// The intersection of a polytope (intersect) adds, for each inequality a'x <= b, a factor s and the
// equality a'(c + G x) + s r = m, with a linear program for r and m. Here the inequality stays one:
// a'G x <= b - a'c, widened by what carrying the row onto the factors rounds off (zero when up and
// down agree) and by the error interval of the set (zero). An equality is its two halves, and no
// row is skipped for being redundant. The result is bit-exact with the formalized float definition;
// boxing it by interval_tight keeps the rows, as the linear programs of interval do.
//
// Syntax:
//           ConZonotope::Cut K = cz.cut(P);
//           ConZonotope::Cut K2 = K.linear_map(M);
//
// Inputs:
//           P - the polytope (halfspaces and equalities), M - a matrix (m, n)
//
// Outputs:
//           K - the set and its rows C x <= d on the factors
//           K2 - the image of K
//
// See also: intersect, interval_tight

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the rows stay rows on the factors instead of slack factors
// CORA.cpp: coracpp/conZonotope/cut
// CORALean: ContSet/ConZonotope/Float/Operations/CutFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The dot product of a and the column j of the (n, h) matrix G, summed from the last term.
double aux_dot(const double *a, const Vec &G, int64_t n, int64_t h, int64_t j) {
    double acc = 0.0;
    for (int64_t l = n; l-- > 0;) {
        acc = a[l] * G[std::size_t(l * h + j)] + acc;
    }
    return acc;
}

/// The rows a x <= r of the polytope with its equalities as two halves, the rows of a first.
std::pair<Vec, Vec> aux_rows(const Polytope::Constraints &H) {
    const Vec A = priv_host_rows(H.A), b = priv_host_rows(H.b), Ae = priv_host_rows(H.Ae),
              be = priv_host_rows(H.be);
    Vec a = A, r;
    for (const double x : b) {
        r.push_back(x + 0.0);
    }
    a.insert(a.end(), Ae.begin(), Ae.end());
    for (const double x : be) {
        r.push_back(x + 0.0);
    }
    for (const double x : Ae) {
        a.push_back(-x);
    }
    for (const double x : be) {
        r.push_back(-x + 0.0);
    }
    return {a, r};
}

/// Each row a x <= r onto the factors: C = a'G, and d = r - a'c widened by what rounding C may
/// lose (zero at nearest rounding, where both roundings of an entry agree) and by the set's error
/// interval (zero).
std::pair<Vec, Vec> aux_onto_factors(const std::pair<Vec, Vec> &rows, const Tensor &center,
                                     const Tensor &generators) {
    const int64_t n = center.shape()[0], h = generators.size(-2);
    const auto &[a, r] = rows;
    const Vec c = center.expand_dims(-1).data(), G = generators.matrix_transpose().data();
    Vec C, d;
    for (std::size_t i = 0; i < r.size(); ++i) {
        const double *row = a.data() + std::ptrdiff_t(i) * n;
        double gap = 0.0;
        for (int64_t j = 0; j < h; ++j) {
            C.push_back(aux_dot(row, G, n, h, j));
            gap = gap + (C.back() + -C.back());
        }
        const double slack = r[i] - aux_dot(row, c, n, 1, 0);
        d.push_back((slack + gap) + 0.0);
    }
    return {C, d};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::cut are wrong.
void aux_check_inputs(const ConZonotope &self, const Polytope &P, const Tensor &c) {
    priv_check_polytope(self, P, c, "a single set, not a batch");
}

/// Raises if the inputs of Cut::linear_map are wrong.
void aux_check_inputs(const Tensor &M, const Tensor &c) {
    if (!(M.ndim() == 2 && M.shape()[1] == c.shape().back())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(c.shape().back()) +
                      " columns, got the shape " + shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope::Cut ConZonotope::cut(const Polytope &P) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P, c_);
    }

    // 1. the constraints as rows
    const std::pair<Vec, Vec> rows = aux_rows(P.constraints());
    // 2. each row onto the factors
    const auto [C, d] = aux_onto_factors(rows, c_, G_);
    // 3. the number of rows
    const int64_t q = int64_t(rows.second.size()), h = G_.size(-2);
    // 4. the set with its rows (none: the empty blocks)
    return {c_,
            G_,
            A(),
            b(),
            q == 0 ? zeros_block(c_.expand_dims(-1), 0, h)
                   : Tensor::like(c_.expand_dims(-1), C, {q, h}),
            q == 0 ? c_.zeros_like({0}) : Tensor::like(c_.expand_dims(-1), d, {q})};
}

ConZonotope::Cut ConZonotope::Cut::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M, c);
    }

    // 1. the center and the generator rows map, the rows on the factors stay
    const auto [c2, G2] = Tensor::zonotope_linear_map(M, c, G);
    // 2. the mapped cut
    return {c2, G2, A, b, C, d};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
