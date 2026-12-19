// unite - a constrained polynomial zonotope that contains the union of two sets
//
// The union of two constrained polynomial zonotopes is enclosed by one over the factors of both,
// two new factors and a constraint block [1]: the new factors a_1, a_2 with a_1 a_2 = 1 take the
// values (1, 1) or (-1, -1) (and, through the constraint block over all pairs of factors, switch
// between the two sets), the center is the mean of the centers, and the constraints of the sets
// are scaled by one half. The independent generators are those of one set, or the enclosure of
// both if both have some. Other sets are converted first.
//
// Syntax:
//           S = cPZ.unite(cPZ2);
//           S = cPZ.unite(pZ);
//           S = cPZ.unite(Z);
//           S = cPZ.unite(cZ);
//           S = cPZ.unite(I);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           cPZ2 - a constrained polynomial zonotope of dimension n
//           pZ - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n
//           cZ - a constrained zonotope of dimension n
//           I - an interval of dimension n
//
// Outputs:
//           S - a constrained polynomial zonotope that contains both sets
//
// Guarantee: outer
//
// See also: convex_hull, enclose
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Constrained polynomial zonotopes", Acta Informatica, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns (monomials) of a constraint block as they are written, one vector of p entries each.
using Monomials = std::vector<std::vector<int>>;

/// The constraint block that ties the two new factors to the pairs of factors of both sets: the
/// monomials (over 2 + p1 + p2 factors) and their coefficients; the right-hand side is 0.
struct Block {
    Monomials EC;
    std::vector<double> A;
};

/// The block of the union: the base monomials, and one for every pair of factors.
Block aux_block(std::size_t p1, std::size_t p2) {
    const std::size_t p = 2 + p1 + p2;
    Block B;
    auto add = [&](std::vector<int> col, double a) {
        B.EC.push_back(std::move(col));
        B.A.push_back(a);
    };
    auto unit = [&](std::size_t row, int value) {
        std::vector<int> col(p, 0);
        col[row] = value;
        return col;
    };
    // the base: a_1 a_2 and a_2^... as in the paper
    std::vector<int> first(p, 0);
    first[0] = 1;
    add(first, 1.0);
    std::vector<int> second(p, 0);
    second[1] = 1;
    add(second, -1.0);
    for (std::size_t i = 0; i < p1; ++i) {
        add(unit(2 + i, 2), 0.5 / double(p1));
    }
    for (std::size_t i = 0; i < p1; ++i) {
        std::vector<int> col(p, 0);
        col[0] = 1;
        col[2 + i] = 2;
        add(col, -0.5 / double(p1));
    }
    for (std::size_t j = 0; j < p2; ++j) {
        add(unit(2 + p1 + j, 2), -0.5 / double(p2));
    }
    for (std::size_t j = 0; j < p2; ++j) {
        std::vector<int> col(p, 0);
        col[0] = 1;
        col[2 + p1 + j] = 2;
        add(col, -0.5 / double(p2));
    }
    // the pairs of factors, twice
    for (const int lead : {0, 1}) {
        for (std::size_t i = 0; i < p1; ++i) {
            for (std::size_t j = 0; j < p2; ++j) {
                std::vector<int> col(p, 0);
                col[0] = lead;
                col[2 + i] = 2;
                col[2 + p1 + j] = 2;
                add(col, lead == 0 ? -0.25 / double(p1 * p2) : 0.25 / double(p1 * p2));
            }
        }
    }
    return B;
}


// Constraints -------------------------------------------------------------------------------------

/// The constraints of the union over the factors (a_1, a_2, those of the first set, those of the
/// second): the matrix (rows x columns, row-major), the offsets and the monomials.
struct Constraints {
    std::vector<double> A, b;
    Monomials EC;
    std::size_t cols = 0;
};

/// The constraint system: a_1 a_2 = 1, the block, and the constraints of both sets, halved, with
/// the offsets on the monomial a_1.
Constraints aux_constraints(const ConPolyZono &X, const ConPolyZono &Y) {
    const std::size_t p1 = X.ids().size(), p2 = Y.ids().size(), p = p1 + p2 + 2;
    const Block B = aux_block(p1, p2);
    const std::size_t m1 = std::size_t(X.A().size(0)), m2 = std::size_t(Y.A().size(0));
    const std::size_t q1 = X.constraints().exponents().size(),
                      q2 = Y.constraints().exponents().size();
    Constraints C;
    C.cols = 1 + B.EC.size() + q1 + q2 + 1;
    C.A.assign((2 + m1 + m2) * C.cols, 0.0);
    C.b.assign(2 + m1 + m2, 0.0);
    // a_1 a_2 = 1, then the block
    C.EC = {std::vector<int>(p, 0)};
    C.EC[0][0] = 1;
    C.EC[0][1] = 1;
    C.A[0] = 1.0;
    C.b[0] = 1.0;
    for (std::size_t k = 0; k < B.EC.size(); ++k) {
        C.EC.push_back(B.EC[k]);
        C.A[C.cols + 1 + k] = B.A[k];
    }
    // the constraints of both sets on their own factors
    const std::vector<double> A1 = X.A().data(), A2 = Y.A().data(), b1 = X.b().data(),
                              b2 = Y.b().data();
    const std::size_t base = 1 + B.EC.size();
    for (std::size_t k = 0; k < q1; ++k) {
        std::vector<int> col(p, 0);
        std::copy(X.constraints().exponents()[k].begin(), X.constraints().exponents()[k].end(),
                  col.begin() + 2);
        C.EC.push_back(col);
        for (std::size_t r = 0; r < m1; ++r) {
            C.A[(2 + r) * C.cols + base + k] = A1[r * q1 + k];
        }
    }
    for (std::size_t k = 0; k < q2; ++k) {
        std::vector<int> col(p, 0);
        std::copy(Y.constraints().exponents()[k].begin(), Y.constraints().exponents()[k].end(),
                  col.begin() + 2 + std::ptrdiff_t(p1));
        C.EC.push_back(col);
        for (std::size_t r = 0; r < m2; ++r) {
            C.A[(2 + m1 + r) * C.cols + base + q1 + k] = A2[r * q2 + k];
        }
    }
    // the offsets: the monomial a_1
    C.EC.emplace_back(p, 0);
    C.EC.back()[0] = 1;
    for (std::size_t r = 0; r < m1; ++r) {
        C.A[(2 + r) * C.cols + C.cols - 1] = -0.5 * b1[r];
        C.b[2 + r] = 0.5 * b1[r];
    }
    for (std::size_t r = 0; r < m2; ++r) {
        C.A[(2 + m1 + r) * C.cols + C.cols - 1] = 0.5 * b2[r];
        C.b[2 + m1 + r] = 0.5 * b2[r];
    }
    return C;
}


// States ------------------------------------------------------------------------------------------

/// The generators of the states (rows of n values) with their exponents over the factors
/// (a_1, a_2, X, Y): the half difference of the centers on a_1, then the generators of both.
struct States {
    std::vector<double> G;
    Exponents E;
};

States aux_states(const ConPolyZono &X, const ConPolyZono &Y) {
    const std::size_t n = std::size_t(X.dim()), p1 = X.ids().size(), p2 = Y.ids().size();
    const std::size_t p = p1 + p2 + 2;
    States S;
    const std::vector<double> c1 = X.c().data(), c2 = Y.c().data();
    for (std::size_t r = 0; r < n; ++r) {
        S.G.push_back((c1[r] - c2[r]) / 2.0);
    }
    // the second factor carries no generator of its own
    S.G.insert(S.G.end(), n, 0.0);
    S.E = {std::vector<int>(p, 0), std::vector<int>(p, 0)};
    S.E[0][0] = 1;
    S.E[1][1] = 1;
    const std::vector<double> G1 = X.generators().data(), G2 = Y.generators().data();
    S.G.insert(S.G.end(), G1.begin(), G1.end());
    S.G.insert(S.G.end(), G2.begin(), G2.end());
    for (const std::vector<int> &e : X.exponents()) {
        std::vector<int> col(p, 0);
        std::copy(e.begin(), e.end(), col.begin() + 2);
        S.E.push_back(col);
    }
    for (const std::vector<int> &e : Y.exponents()) {
        std::vector<int> col(p, 0);
        std::copy(e.begin(), e.end(), col.begin() + 2 + std::ptrdiff_t(p1));
        S.E.push_back(col);
    }
    return S;
}

/// The independent generators: those of one set, or the enclosure of both if both have some.
Tensor aux_independent(const ConPolyZono &X, const ConPolyZono &Y) {
    const Tensor &GX = X.independent_generators(), &GY = Y.independent_generators();
    if (GX.size(0) == 0) {
        return GY;
    }
    if (GY.size(0) == 0) {
        return GX;
    }
    const Tensor zero = X.c().zeros_like();
    return Zonotope(zero, GX).enclose(Zonotope(zero, GY)).generators();
}

/// The identifiers: the two new ones, those of X, then new ones for Y.
std::vector<int64_t> aux_ids(const ConPolyZono &X, const ConPolyZono &Y) {
    const int64_t m = X.ids().empty() ? 0 : *std::max_element(X.ids().begin(), X.ids().end());
    const auto p2 = int64_t(Y.ids().size());
    std::vector<int64_t> ids = {m + p2 + 1, m + p2 + 2};
    ids.insert(ids.end(), X.ids().begin(), X.ids().end());
    for (int64_t k = 1; k <= p2; ++k) {
        ids.push_back(m + k);
    }
    return ids;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::unite are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(self.dim() == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets have dimensions " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConPolyZono ConPolyZono::unite(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the constraints over the factors of both sets and the two new ones
    const Constraints C = aux_constraints(*this, S);
    // 2. the states
    const States X = aux_states(*this, S);
    // 3. the independent generators and the identifiers
    const Tensor GI = aux_independent(*this, S);
    const std::vector<int64_t> id = aux_ids(*this, S);
    // 4. the set, compacted
    const auto n = dim(), h = int64_t(X.E.size()), m = int64_t(C.b.size());
    const auto q = int64_t(C.cols);
    return priv_compact_all(ConPolyZono((c() + S.c()) * 0.5, Tensor::like(c(), X.G, {h, n}), X.E,
                                        Tensor::like(c(), C.A, {m, q}), Tensor::like(c(), C.b, {m}),
                                        C.EC, GI, id),
                            machine_eps());
}

ConPolyZono ConPolyZono::unite(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. the set as a constrained polynomial zonotope
    return unite(ConPolyZono(S));
}

ConPolyZono ConPolyZono::unite(const Zonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. the set as a constrained polynomial zonotope
    return unite(ConPolyZono(S));
}

ConPolyZono ConPolyZono::unite(const ConZonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. the set as a constrained polynomial zonotope
    return unite(ConPolyZono(S));
}

ConPolyZono ConPolyZono::unite(const Interval &S) const {
    // check inputs
    InputChecks checks;

    // 1. the set as a constrained polynomial zonotope
    return unite(ConPolyZono(S));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
