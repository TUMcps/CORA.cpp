// test_polytope_private_property - what CORA's private polytope functions do, on random polytopes

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/private/priv_cartProd.m
// PROPERTY: contSet/@polytope/private/priv_cartProd.m
// PROPERTY: contSet/@polytope/private/priv_compact_V.m
// PROPERTY: contSet/@polytope/private/priv_conZonotope_supportFunc.m
// PROPERTY: contSet/@polytope/private/priv_conZonotope_vertices.m
// PROPERTY: contSet/@polytope/private/priv_isFullDim_V.m
// PROPERTY: contSet/@polytope/private/priv_minkDiff.m
// PROPERTY: contSet/@polytope/private/priv_plus_minus_vector.m
// PROPERTY: contSet/@polytope/private/priv_vertices_1D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "record_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::support;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box {-l <= x <= h} in n coordinates cut by one random halfspace that keeps the origin.
Polytope cut_box(Rng &rng, int64_t n) {
    std::vector<double> A, b;
    for (int64_t i = 0; i < 2 * n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            A.push_back(j == i / 2 ? (i % 2 == 0 ? 1.0 : -1.0) : 0.0);
        }
        b.push_back(rng.uniform(1.0, 3.0));
    }
    for (const double a : test::random_direction(rng, int(n))) {
        A.push_back(a);
    }
    b.push_back(rng.uniform(0.5, 2.0));
    return {Tensor::from_data(A, {2 * n + 1, n}), Tensor::from_data(b, {2 * n + 1})};
}

/// The largest d . v over the rows of V.
double best(const Tensor &V, const std::vector<double> &d) { return test::vertex_support(V, d); }

/// Whether the two sets have the same support in random directions.
void same_support(const ContSet &S, const ContSet &T, Rng &rng, const std::string &what) {
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(S.dim()));
        check(test::close(support(S, d), support(T, d), 1e-7), what + ": the same support");
    }
}

/// The hull of random points and its points given twice, plus their mean: compact keeps the set.
void vertex_polytopes(Rng &rng, const std::string &b) {
    const int64_t n = 3;
    const Tensor V = random(rng, {6, n});
    const Tensor mean = V.sum(0).expand_dims(0) * (1.0 / 6);
    const Polytope P(Tensor::concat({V, V, mean}, 0));
    const Polytope C = P.compact("V");
    check(C.is_v_rep() && C.V().size(0) <= 6, b + ": compact keeps no point twice and no mean");
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(n));
        check(test::close(best(C.V(), d), best(V, d)), b + ": compact keeps the hull");
    }
    // full-dimensional exactly if the points span the space
    check(P.is_full_dim(), b + ": six random points span the space");
    const Tensor flat = random(rng, {6, 2}).matmul(random(rng, {2, n}));
    check(!Polytope(flat).is_full_dim(), b + ": points of a plane do not");
    // one dimension: the ends are the least and the largest point
    const Tensor line = random(rng, {7, 1});
    const std::vector<double> x = line.data();
    const std::vector<double> ends = Polytope(line).compact("V").V().data();
    const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
    check(ends.size() == 2 && std::min(ends[0], ends[1]) == *lo &&
              std::max(ends[0], ends[1]) == *hi,
          b + ": compact in one dimension");
    const std::vector<double> u =
        Polytope(Tensor({{1.0}, {-1.0}, {1.0}}), Tensor({*hi, -*lo, *hi + 1.0})).vertices().data();
    check(u.size() == 2 && test::close(std::min(u[0], u[1]), *lo) &&
              test::close(std::max(u[0], u[1]), *hi),
          b + ": the vertices of an interval of constraints");
}

/// The product, the sum with a vector and the Minkowski difference by membership and by support.
void operations(Rng &rng, const std::string &b) {
    const Polytope P = cut_box(rng, 2), Q = cut_box(rng, 2);
    const Polytope product = P.cart_prod(Q);
    check(product.dim() == 4, b + ": cartProd: the dimensions add");
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 4);
        check(test::close(support(product, d), support(P, {d[0], d[1]}) + support(Q, {d[2], d[3]}),
                          1e-7),
              b + ": cartProd: the support of the product");
    }
    const Tensor v = random(rng, {2});
    const Polytope moved = P + v;
    const std::vector<double> shift = v.data();
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 2);
        check(
            test::close(support(moved, d), support(P, d) + d[0] * shift[0] + d[1] * shift[1], 1e-7),
            b + ": plus a vector");
    }
    // x is in P - S exactly if x + s is in P for every vertex s of S
    const Polytope S(random(rng, {4, 2}) * 0.05);
    const Set difference = P.mink_diff(S);
    const Polytope &D = difference.as<Polytope>();
    const std::vector<double> s = S.V().data();
    for (int k = 0; k < 200; ++k) {
        const std::vector<double> x = rng.uniform(2, -3.5, 3.5);
        double margin = -HUGE_VAL;
        const std::vector<double> A = P.A().data(), rhs = P.b().data();
        for (std::size_t i = 0; i < rhs.size(); ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                margin = std::max(margin, A[2 * i] * (x[0] + s[2 * j]) +
                                              A[2 * i + 1] * (x[1] + s[2 * j + 1]) - rhs[i]);
            }
        }
        if (std::abs(margin) > 1e-6) {
            check(D.contains(test::vec(x)).all() == (margin < 0), b + ": minkDiff by membership");
        }
    }
}

/// A polytope written as a constrained zonotope is the same set.
void as_con_zonotope(Rng &rng, const std::string &b) {
    const Polytope P = cut_box(rng, 2);
    for (const std::string method : {"exact:supportFunc", "exact:vertices"}) {
        same_support(P.con_zonotope(method), P, rng, b + ": " + method);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(20);
        for (int k = 0; k < 3; ++k) {
            vertex_polytopes(rng, b);
            operations(rng, b);
            as_con_zonotope(rng, b);
        }
    });
    return test::finish("polytope private property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
