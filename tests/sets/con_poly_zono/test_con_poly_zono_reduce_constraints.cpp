// test_con_poly_zono_reduce_constraints - ConPolyZono reduce_constraints: fewer constraints
//
// Hand cases from CORA (unit test and documentation example, results from MATLAB R2024b, CORA
// v2026.1.0): all constraints removed by substitution, the exact reduction that finds nothing to
// do, a set with two constraints reduced to one; property: the points of random sets lie in the
// interval enclosure of the reduced sets, and the number of constraints is as asked.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/reduceConstraints.m
// PROPERTY: contSet/@conPolyZono/reduceConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set without constraints: center c, generator rows G (h, n) with exponents E, independent GI.
ConPolyZono aux_free(const Tensor &c, const Tensor &G, const Exponents &E, const Tensor &GI,
                     const std::vector<int64_t> &ids) {
    return {PolyZonotope(c, G, GI, E, ids, sets::detail::Verbatim{}),
            PolyLevelSet(c.zeros_like({0, 0}), c.zeros_like({0}), {}, int64_t(ids.size()))};
}

/// The columns of a matrix (rows of the tensor X, one per monomial) by their exponents.
std::map<std::vector<int>, std::vector<double>> aux_by_exponent(const Tensor &X,
                                                                const Exponents &E) {
    std::map<std::vector<int>, std::vector<double>> out;
    const std::vector<double> x = X.data();
    const std::size_t k = E.empty() ? 0 : x.size() / E.size();
    for (std::size_t j = 0; j < E.size(); ++j) {
        std::vector<double> &col = out[E[j]];
        col.resize(k, 0.0);
        for (std::size_t r = 0; r < k; ++r) {
            col[r] += x[j * k + r];
        }
    }
    return out;
}

/// Whether two maps agree within tol.
bool aux_close_maps(const std::map<std::vector<int>, std::vector<double>> &a,
                    const std::map<std::vector<int>, std::vector<double>> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (const auto &[e, v] : a) {
        const auto it = b.find(e);
        if (it == b.end() || it->second.size() != v.size()) {
            return false;
        }
        for (std::size_t r = 0; r < v.size(); ++r) {
            if (std::abs(v[r] - it->second[r]) > 1e-9) {
                return false;
            }
        }
    }
    return true;
}

/// Whether the two sets have the same data up to the order of generators and monomials.
bool aux_same(const ConPolyZono &A, const ConPolyZono &B) {
    // the constraint monomials as rows (one per monomial) of A transposed
    const auto monomials = [](const ConPolyZono &S) {
        const std::vector<double> a = S.A().data();
        const auto q = std::size_t(S.A().size(1)), m = std::size_t(S.A().size(0));
        std::vector<double> t(q * m);
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t j = 0; j < q; ++j) {
                t[j * m + r] = a[r * q + j];
            }
        }
        return Tensor::like(S.c(), t, {int64_t(q), int64_t(m)});
    };
    return A.ids() == B.ids() && test::close(A.c(), B.c(), 1e-9) &&
           test::close(A.b(), B.b(), 1e-9) &&
           aux_close_maps(aux_by_exponent(A.generators(), A.exponents()),
                          aux_by_exponent(B.generators(), B.exponents())) &&
           aux_close_maps(aux_by_exponent(monomials(A), A.constraints().exponents()),
                          aux_by_exponent(monomials(B), B.constraints().exponents())) &&
           test::close(A.independent_generators(), B.independent_generators(), 1e-9);
}

/// The cases of CORA.
void hand_cases(const std::string &b) {
    // the unit test: three constraints monomials, all removed
    const ConPolyZono S(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 1, 1, 1, -1, 1}, {4, 2}),
                        {{1, 0, 0}, {0, 1, 0}, {1, 1, 1}, {2, 0, 1}},
                        Tensor::from_data({1, -0.5, 0.5}, {1, 3}), vec({0.5}),
                        {{0, 1, 0}, {1, 0, 1}, {2, 0, 0}}, Tensor::zeros({0, 2}), {1, 2, 3});
    const ConPolyZono expected =
        aux_free(vec({0.0, 0.5}),
                 Tensor::from_data({1, 0, 0, -0.5, -1, 1, 0.5, 0.5, -0.5, -0.5, 0.5, 1}, {6, 2}),
                 {{1, 0}, {2, 0}, {2, 1}, {2, 2}, {3, 1}, {1, 1}}, Tensor::zeros({0, 2}), {1, 3});
    check(aux_same(S.reduce_constraints(0), expected), b + ": all constraints removed");
    check(aux_same(S.reduce_constraints(), expected), b + ": the exact reduction does the same");
    // the example of the documentation: one constraint, removed by the largest monomial
    const ConPolyZono D(
        vec({0.0, 0.0}), Tensor::from_data({1, -2, 0, 1, 0.1, 0.2}, {3, 2}),
        {{1, 0, 0}, {2, 1, 0}, {2, 0, 0}}, Tensor::from_data({1, 0.25, 0.2}, {1, 3}), vec({1.0}),
        {{0, 1, 0}, {0, 0, 1}, {2, 0, 0}}, Tensor::from_data({0, 0.1}, {1, 2}), {1, 2, 3});
    const ConPolyZono Dr =
        aux_free(vec({0.0, 0.0}), Tensor::from_data({1, -2, 0, -0.25, 0, -0.2, 0.1, 1.2}, {4, 2}),
                 {{1, 0}, {2, 1}, {4, 0}, {2, 0}}, Tensor::from_data({0, 0.1}, {1, 2}), {1, 3});
    check(aux_same(D.reduce_constraints(0), Dr), b + ": the example of the documentation");
    check(aux_same(D.reduce_constraints(), D.compact()), b + ": nothing exact to remove");
    // two constraints reduced to one
    const ConPolyZono T(vec({0.0, 1.0}),
                        Tensor::from_data({1, 0, 0.5, 1, -1, 1, 0.2, -0.3}, {4, 2}),
                        {{1, 0, 0}, {0, 1, 0}, {1, 1, 1}, {2, 0, 1}},
                        Tensor::from_data({1, -0.5, 0.5, 0, 0.3, 0, -0.2, 1}, {2, 4}),
                        vec({0.5, 0.2}), {{0, 1, 0}, {1, 0, 1}, {2, 0, 0}, {0, 1, 1}},
                        Tensor::from_data({0.1, 0, 0, 0.2}, {2, 2}), {1, 2, 3});
    const ConPolyZono T1(
        vec({0.0, 1.0}),
        Tensor::from_data({0.2, -0.3, 1, 0, 0.5, 1, 0.2, -0.3, -1, 1, -0.4, 0.6}, {6, 2}),
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {1, 0, 2}, {1, 1, 1}, {0, 1, 1}},
        Tensor::from_data({0.3, -0.2, 1}, {1, 3}), vec({0.2}), {{0, 1, 0}, {2, 0, 0}, {0, 1, 1}},
        Tensor::from_data({0.1, 0, 0, 0.2}, {2, 2}), {1, 2, 3});
    check(aux_same(T.reduce_constraints(1), T1), b + ": two constraints to one");
}

/// Points of the original (factors that meet the constraint) lie in the enclosure of the reduced
/// set, for every number of constraints.
void property(const std::string &b) {
    const ConPolyZono S(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 1, 1, 1, -1, 1}, {4, 2}),
                        {{1, 0, 0}, {0, 1, 0}, {1, 1, 1}, {2, 0, 1}},
                        Tensor::from_data({1, -0.5, 0.5}, {1, 3}), vec({0.5}),
                        {{0, 1, 0}, {1, 0, 1}, {2, 0, 0}}, Tensor::zeros({0, 2}), {1, 2, 3});
    const ConPolyZono R0 = S.reduce_constraints(0), R1 = S.reduce_constraints(1);
    const ConPolyZono Rx = S.reduce_constraints();
    Rng rng(4);
    for (int k = 0; k < 6; ++k) {
        // the factors a1, a3 are free, a2 - 0.5 a1 a3 + 0.5 a1^2 = 0.5 fixes a2
        const double a1 = rng.uniform(-0.8, 0.8), a3 = rng.uniform(-0.8, 0.8);
        const double a2 = 0.5 + 0.5 * a1 * a3 - 0.5 * a1 * a1;
        const std::vector<double> x = {a1 + a2 * a1 * a3 - a1 * a1 * a3,
                                       a2 + a1 * a2 * a3 + a1 * a1 * a3};
        check(in_box(S, x) && in_box(R0, x) && in_box(R1, x) && in_box(Rx, x),
              b + ": the point is in the reduced sets");
    }
}

/// A random set with two constraints whose pivots a3 and a4 appear linearly and only in their row,
/// and h random state monomials over the four factors with exponents up to 2.
struct Pivoted {
    ConPolyZono S;
    std::vector<double> row1, row2, b;
    Tensor G;
    Exponents E;
};

Pivoted aux_pivoted(Rng &rng, int64_t h) {
    // the state generators: random monomials, some of them powers of the pivots
    const std::vector<double> g = rng.uniform(std::size_t(2 * h), -1.0, 1.0);
    // the exponents of the states, the first two fixed
    Exponents E;
    for (int64_t j = 0; j < h; ++j) {
        const std::vector<double> u = rng.uniform(4, 0.0, 3.0);
        E.push_back({int(u[0]), int(u[1]), int(u[2]), int(u[3])});
    }
    E[0] = {0, 0, 2, 0};
    E[1] = {1, 0, 0, 1};
    // the constraints a3 + r1 a1 + r2 a1 a2 = b1 and a4 + r3 a2 + r4 a1 = b2
    const std::vector<double> r = rng.uniform(4, -0.3, 0.3), b = rng.uniform(2, -0.2, 0.2);
    const Tensor G = Tensor::from_data(g, {h, 2});
    const ConPolyZono S(
        vec({0.0, 0.0}), G, E,
        Tensor::from_data({1, r[0], r[1], 0, 0, 0, 0, 0, 0, r[3], r[2], 1}, {2, 6}), vec(b),
        {{0, 0, 1, 0}, {1, 0, 0, 0}, {1, 1, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}},
        Tensor::zeros({0, 2}), {1, 2, 3, 4});
    return {S, {r[0], r[1]}, {r[2], r[3]}, b, G, E};
}

/// A point of the set: free a1, a2, the pivots from the constraints; none if a pivot leaves [-1,
/// 1].
std::optional<std::vector<double>> aux_point(const Pivoted &P, double a1, double a2) {
    const double a3 = P.b[0] - P.row1[0] * a1 - P.row1[1] * a1 * a2;
    const double a4 = P.b[1] - P.row2[0] * a2 - P.row2[1] * a1;
    if (std::abs(a3) > 1 || std::abs(a4) > 1) {
        return std::nullopt;
    }
    // the point: the sum of the monomials times their generators
    const std::vector<double> a = {a1, a2, a3, a4}, g = P.G.data();
    std::vector<double> x = {0.0, 0.0};
    for (std::size_t j = 0; j < P.E.size(); ++j) {
        double m = 1.0;
        for (std::size_t i = 0; i < 4; ++i) {
            m *= std::pow(a[i], P.E[j][i]);
        }
        x[0] += g[2 * j] * m;
        x[1] += g[2 * j + 1] * m;
    }
    return x;
}

/// Random sets with powers of the constraint monomials: the points of the set lie in the
/// enclosures of every reduction; a set beyond the generator limit is boxed in part.
void random_sets(const std::string &b) {
    Rng rng(7);
    for (const int64_t h : {6, 9, 12, 1100}) {
        // the set and its reductions to no, one and the exact constraints
        const Pivoted P = aux_pivoted(rng, h);
        const std::vector<ConPolyZono> R = {P.S.reduce_constraints(0), P.S.reduce_constraints(1),
                                            P.S.reduce_constraints()};
        check(R[0].A().size(0) == 0 && R[1].A().size(0) <= 1,
              b + ": the constraints left, " + std::to_string(h) + " generators");
        // points of the set from random free factors
        int tested = 0;
        for (int k = 0; k < 40 && tested < 8; ++k) {
            const std::vector<double> a = rng.uniform(2, -1.0, 1.0);
            const auto x = aux_point(P, a[0], a[1]);
            if (!x) {
                continue;
            }
            ++tested;
            check(in_box(R[0], *x) && in_box(R[1], *x) && in_box(R[2], *x),
                  b + ": a point of the set in the reductions, " + std::to_string(h) +
                      " generators");
        }
        check(tested > 0, b + ": points were found");
    }
}

/// Constraints a3 + a1 + a5 = b1 and a4 + a2 + a6 = b2 whose monomials appear in the states only
/// as their powers: every removal keeps the dependencies and leaves factors outside [-1, 1], so the
/// error estimate picks one; the points of the set lie in the enclosures of the reductions.
void estimated_removals(const std::string &b) {
    Rng rng(11);
    for (int k = 0; k < 4; ++k) {
        // the states g . (a1, a2, a3, a3^2, a4, a4^2, a5, a6)
        const std::vector<double> g = rng.uniform(16, -1.0, 1.0), c = rng.uniform(2, -0.3, 0.3);
        const ConPolyZono S(vec({0.0, 0.0}), Tensor::from_data(g, {8, 2}),
                            {{1, 0, 0, 0, 0, 0},
                             {0, 1, 0, 0, 0, 0},
                             {0, 0, 1, 0, 0, 0},
                             {0, 0, 2, 0, 0, 0},
                             {0, 0, 0, 1, 0, 0},
                             {0, 0, 0, 2, 0, 0},
                             {0, 0, 0, 0, 1, 0},
                             {0, 0, 0, 0, 0, 1}},
                            Tensor::from_data({1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1}, {2, 6}), vec(c),
                            {{0, 0, 1, 0, 0, 0},
                             {1, 0, 0, 0, 0, 0},
                             {0, 0, 0, 0, 1, 0},
                             {0, 0, 0, 1, 0, 0},
                             {0, 1, 0, 0, 0, 0},
                             {0, 0, 0, 0, 0, 1}},
                            Tensor::zeros({0, 2}), {1, 2, 3, 4, 5, 6});
        // the reductions to no, one and the exact constraints
        const std::vector<ConPolyZono> R = {S.reduce_constraints(0), S.reduce_constraints(1),
                                            S.reduce_constraints()};
        check(R[0].A().size(0) == 0 && R[1].A().size(0) <= 1, b + ": the constraints left");
        // points: a1, a2, a5, a6 free, a3 and a4 from the constraints
        int tested = 0;
        for (int t = 0; t < 40 && tested < 6; ++t) {
            const std::vector<double> a = rng.uniform(4, -1.0, 1.0);
            const double a3 = c[0] - a[0] - a[2], a4 = c[1] - a[1] - a[3];
            if (std::abs(a3) > 1 || std::abs(a4) > 1) {
                continue;
            }
            ++tested;
            const std::vector<double> m = {a[0], a[1], a3, a3 * a3, a4, a4 * a4, a[2], a[3]};
            std::vector<double> x = {0.0, 0.0};
            for (std::size_t j = 0; j < m.size(); ++j) {
                x[0] += g[2 * j] * m[j];
                x[1] += g[2 * j + 1] * m[j];
            }
            check(in_box(R[0], x) && in_box(R[1], x) && in_box(R[2], x),
                  b + ": a point of the set in the estimated reductions");
        }
        check(tested > 0, b + ": points were found");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
        random_sets(b);
        estimated_removals(b);
    });
    check(test::raises([] { (void)known().reduce_constraints(-1); }, Error::wrong_value),
          "reduce_constraints: a negative number");
    {
        ChecksScope off(false);
        check(known().reduce_constraints(5).dim() == 2, "reduce_constraints: checks off");
    }
    return test::finish("con_poly_zono reduce_constraints");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
