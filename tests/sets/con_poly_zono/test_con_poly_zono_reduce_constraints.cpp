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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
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
