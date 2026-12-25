// test_zonotope_contains_points - points in a zonotope, by hand and in random sets

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number next to x, away from zero.
double aux_out(double x) { return std::nextafter(x, 2 * x); }

/// Stated property: in the box [-1, 3] x [-2, 2] a corner is in, one ulp beyond a face is not, and
/// a tolerance takes it in.
void on_a_box(const std::string &b) {
    const Zonotope Z(vec({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    check(Z.contains(vec({3.0, 2.0})).all(), b + ": a corner");
    check(Z.contains(vec({-1.0, -2.0})).all(), b + ": the opposite corner");
    check(!Z.contains(vec({aux_out(3.0), 0.0})).all(), b + ": one ulp right of the box");
    check(!Z.contains(vec({0.0, aux_out(2.0)})).all(), b + ": one ulp above the box");
    check(Z.contains(vec({aux_out(3.0), 0.0}), "exact", default_tol(DType::float64)).all(),
          b + ": one ulp within the tolerance");
}

/// Stated property: in the hexagon of the generators (1, 0), (0, 1), (1, 1) the vertex (2, 2) and
/// the edge point (1.5, 0) are in, one ulp beyond is not, on the facets and in the batch alike.
void on_a_hexagon(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    for (const std::string method : {"exact", "exact:polymax"}) {
        check(Z.contains(vec({2.0, 2.0}), method).all(), b + ": a vertex, " + method);
        check(!Z.contains(vec({aux_out(2.0), 2.0}), method).all(), b + ": one ulp out, " + method);
    }
    // a batch of two by two points: in, out, in (an edge), out
    const Tensor points = Tensor::stack({Tensor({{2.0, 2.0}, {aux_out(2.0), aux_out(2.0)}}),
                                         Tensor({{2.0, 1.0}, {2.0, aux_out(0.0)}})},
                                        0);
    const Tensor flags = Z.contains(points).tensor();
    check(flags.shape() == Shape{2, 2}, b + ": one flag per point");
    check(flags.data()[0] == 1 && flags.data()[1] == 0 && flags.data()[2] == 1,
          b + ": the flags of the batch");
    // the same answer through the class of all sets
    const ContSet &S = Z;
    check(S.contains(points).tensor().data() == flags.data(), b + ": as a set of any class");
}

/// Stated property: a segment holds its points and ends exactly, nothing an ulp beside or beyond,
/// and itself; a point holds only itself; unknown methods and wrong shapes are refused.
void on_a_segment(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(Z.contains(vec({0.5, 0.5})).all() && Z.contains(vec({1.0, 1.0})).all(), b + ": on it");
    check(!Z.contains(vec({0.5, aux_out(0.5)})).all(), b + ": one ulp off the span");
    check(!Z.contains(vec({aux_out(1.0), aux_out(1.0)})).all(), b + ": one ulp beyond the end");
    check(Z.contains(Z) && Z.contains(Z * 0.5), b + ": itself and its half");
    check(!Z.contains(Zonotope(Z.center(), Z.generators() * aux_out(1.0))), b + ": a longer one");
    // the slope 1/3 is no number in doubles: (3, 1) spans it, (1.5, 0.5) is on it
    const Zonotope third(vec({0.0, 0.0}), Tensor({{3.0, 1.0}}));
    check(third.contains(vec({1.5, 0.5})).all(), b + ": a third of the way");
    check(!third.contains(vec({1.0, 1.0 / 3.0})).all(), b + ": the rounded third is beside it");
    const Zonotope point(vec({1.0, 2.0}), Tensor::zeros({0, 2}));
    check(point.contains(vec({1.0, 2.0})).all() && point.contains(point), b + ": a point itself");
    check(!point.contains(vec({1.0, aux_out(2.0)})).all() && !point.contains(Z), b + ": no other");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0}), "approx:st"); }, Error::no_specific_alg),
          b + ": a method for sets only");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0, 0.0})); }, Error::dimension_mismatch),
          b + ": a point of another dimension");
}

/// Stated property: a plane in 3-D and in 5-D is decided like a hexagon in the plane, by "exact".
void on_a_plane(const std::string &b) {
    for (const int64_t n : {3, 5}) {
        // the hexagon of (1, 0), (0, 1), (1, 1), lifted by x3 = 3 x1 + x2
        std::vector<double> G(static_cast<std::size_t>(3 * n), 0.0);
        const std::vector<std::vector<double>> rows{{1, 0, 3}, {0, 1, 1}, {1, 1, 4}};
        for (std::size_t k = 0; k < 3; ++k) {
            for (std::size_t i = 0; i < 3; ++i) {
                G[k * static_cast<std::size_t>(n) + i] = rows[k][i];
            }
        }
        const Zonotope Z(Tensor::zeros({n}), Tensor::from_data(G, {3, n}));
        std::vector<double> x(static_cast<std::size_t>(n), 0.0);
        x[0] = x[1] = 2;
        x[2] = 8;
        check(Z.contains(Tensor::from_data(x, {n})).all(), b + ": a vertex of the plane");
        x[2] = aux_out(8.0);
        check(!Z.contains(Tensor::from_data(x, {n})).all(), b + ": one ulp off the plane");
        x[0] = aux_out(2.0);
        x[2] = 3 * x[0] + 2;
        check(!Z.contains(Tensor::from_data(x, {n})).all(), b + ": one ulp beyond the facet");
        check(Z.contains(Z) && !Z.contains(Zonotope(Z.center(), Z.generators() * aux_out(1.0))),
              b + ": itself, no larger one");
    }
}

/// Stated property: in random sets of dimension 2 to 5 the points c + G x with |x_i| <= 0.9 are in,
/// and the points beyond the support value along a direction are not.
void on_random_sets(const std::string &b) {
    cora::Rng rng(19);
    for (int64_t n = 2; n <= 5; ++n) {
        const int64_t m = n + 2;
        const Tensor c = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n});
        const Tensor G = Tensor::from_data(rng.normal(std::size_t(m * n), 1.0), {m, n});
        const Zonotope Z(c, G);
        const Tensor x = Tensor::from_data(rng.normal(std::size_t(20 * m), 1.0), {20, m});
        const Tensor inside = c + (x.divide(x.abs().max(-1, true)) * 0.9).matmul(G);
        check(Z.contains(inside).all(), b + ": points inside, dimension " + std::to_string(n));
        // along the first axis, beyond the half-width there
        const double beyond = 1.01 * G.abs().sum(0).data()[0];
        std::vector<double> step(std::size_t(n), 0.0);
        step[0] = beyond;
        const Tensor outside = c + Tensor::from_data(step, {n});
        check(!Z.contains(outside).any(), b + ": a point outside, dimension " + std::to_string(n));
    }
}

/// Stated property: operands of two dtypes are refused, for points and sets, although the exact
/// tests read the numbers on the host; also inside another operation, where inputs are not checked.
void operands_that_do_not_mix(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Tensor p = vec({0.0, 0.0}).to(DType::float32);
    const Zonotope S(p, Tensor::zeros({0, 2}).to(DType::float32));
    const Interval I(p, p);
    check(test::raises([&] { Z.contains(p); }, Error::wrong_value), b + ": a point");
    check(test::raises([&] { Z.contains(S); }, Error::wrong_value), b + ": a zonotope");
    check(test::raises([&] { Z.contains(I); }, Error::wrong_value), b + ": an interval");
    const InputChecks outer;
    check(test::raises([&] { Z.contains(S); }, Error::wrong_value), b + ": a nested call");
}

/// Stated property: a point that is beyond a facet by 1.8e-15, exactly, is not in a zonotope of
/// dimension 4, and one inside is (the facet has the integer normal (-4, 45, 36,
/// 24), on which the generators reach 82 and the point more).
void beyond_a_facet_in_four_dimensions(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0, 0.0, 0.0}), Tensor({{-3.0, 4.0, -4.0, -2.0},
                                                        {-3.0, 0.0, 1.0, -2.0},
                                                        {0.0, -4.0, 3.0, 3.0},
                                                        {-4.0, 1.0, -3.0, 0.0},
                                                        {-1.0, 1.0, -1.0, -2.0}}));
    check(!Z.contains(vec({3.4999999999999996, -2.0, 4.0, 1.75})).all(), b + ": beyond the facet");
    check(Z.contains(vec({3.75, -2.0, 4.0, 1.75})).all(), b + ": inside");
}

/// Stated property: with so many facets that none is taken, a point outside is not in, one well
/// inside is, and one on the boundary may read either way.
void with_many_facets(const std::string &b) {
    cora::Rng rng(5);
    const int64_t n = 4, m = 30;
    std::vector<double> G(std::size_t(n * m));
    rng.uniform(G.data(), n * m, -1.0, 1.0);
    const Zonotope Z(Tensor::zeros({n}), Tensor::from_data(G, {m, n}));
    for (int k = 0; k < 20; ++k) {
        const auto size = static_cast<std::size_t>(n);
        std::vector<double> h(size);
        rng.uniform(h.data(), n, -1.0, 1.0);
        // the vertex of the direction h
        std::vector<double> v(size, 0.0);
        for (int64_t j = 0; j < m; ++j) {
            double d = 0;
            for (int64_t i = 0; i < n; ++i) {
                d += h[std::size_t(i)] * G[std::size_t(j * n + i)];
            }
            for (int64_t i = 0; i < n; ++i) {
                v[std::size_t(i)] += (d > 0 ? 1.0 : -1.0) * G[std::size_t(j * n + i)];
            }
        }
        const Tensor vertex = Tensor::from_data(v, {n});
        check(!Z.contains(vertex * (1.0 + 1e-13)).all(), b + ": beyond a vertex");
        check(!Z.contains(vertex * aux_out(1.0)).all(), b + ": one ulp beyond a vertex");
        check(Z.contains(vertex * (1.0 - 1e-9)).all(), b + ": short of a vertex");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        on_a_box(b);
        on_a_hexagon(b);
        on_a_segment(b);
        on_a_plane(b);
        on_random_sets(b);
        beyond_a_facet_in_four_dimensions(b);
        with_many_facets(b);
        operands_that_do_not_mix(b);
    });
    return test::finish("zonotope contains points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
