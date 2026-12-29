// test_zonotope_ellipsoid - Zonotope::ellipsoid: the ellipsoid of a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m
// CORA: contSet/@zonotope/private/priv_MVEE.m
// CORA: contSet/@zonotope/private/priv_MVIE.m
// PROPERTY: contSet/@zonotope/private/priv_MVEE.m
// PROPERTY: contSet/@zonotope/private/priv_MVIE.m
// CORA: contSet/@zonotope/private/priv_encEllipsoid.m
// CORA: contSet/@zonotope/private/priv_inscEllipsoid.m
// PROPERTY: contSet/@zonotope/private/priv_encEllipsoid.m
// PROPERTY: contSet/@zonotope/private/priv_inscEllipsoid.m
// PROPERTY: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape matrix is n G' G (outer) or G' G (inner); a point has Q = 0.
void shape_matrix(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid E = Z.ellipsoid();
    check(close(E.Q(), {2, 0, 0, 8}, 1e-14) && close(E.q(), {1, 2}, 0), b + ": outer");
    check(close(Z.ellipsoid("inner:norm").Q(), {1, 0, 0, 4}, 1e-14), b + ": inner");
    check(Z.ellipsoid("outer:exact").contains(Z), b + ": the outer ellipsoid holds the zonotope");
    check(close(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2})).ellipsoid().Q(), {0, 0, 0, 0}, 0),
          b + ": a point");
    check(Ellipsoid(Z).isequal(E), b + ": the constructor forwards to the member");
}

/// More generators than n: the norm-based outer ellipsoid holds the zonotope, the inner one lies in
/// it (sampled boundary points), and the inner one is not larger than the outer one.
void norm_based(const std::string &b) {
    Rng rng(2026);
    for (const int64_t n : {2, 3}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, n + 3);
        const Ellipsoid outer = Z.ellipsoid("outer:norm"), inner = Z.ellipsoid("inner:norm");
        check(outer.contains(Z.rand_point(80, "extreme", rng), "exact", 1e-7).all(),
              b + ": the outer ellipsoid holds the zonotope");
        check(Z.contains(inner.rand_point(80, "extreme", rng), "exact", 1e-7).all(),
              b + ": the inner ellipsoid lies in the zonotope");
        check(inner.volume().item() <= outer.volume().item(), b + ": inner is smaller");
        check(close(outer.q(), Z.center(), 0) && close(inner.q(), Z.center(), 0),
              b + ": the center");
    }
}

/// The norm-based ellipsoids of generators of any direction: the outer ones hold every corner, the
/// one by the exact norm touches one, and the inner one lies in the zonotope.
void norm_based_corners(const std::string &b) {
    Rng rng(20);
    for (int k = 0; k < 20; ++k) {
        const int64_t n = 2 + k % 2, m = n + 3;
        const Tensor G = Tensor::from_data(rng.normal(std::size_t(n * m), 1.0), {m, n});
        const Zonotope Z(Tensor::zeros({n}), G);
        // the largest value of the quadratic form over the corners
        const auto farthest = [&](const Ellipsoid &E) {
            const Tensor inverse = E.Q().pinv();
            double most = 0.0;
            for (int64_t signs = 0; signs < int64_t(1) << m; ++signs) {
                std::vector<double> s;
                s.reserve(std::size_t(m));
                for (int64_t j = 0; j < m; ++j) {
                    s.push_back((signs >> j) % 2 == 0 ? 1.0 : -1.0);
                }
                const Tensor v = Tensor::from_data(s, {1, m}).matmul(G);
                most = std::max(most, v.matmul(inverse).matmul(v.matrix_transpose()).item());
            }
            return most;
        };
        // the norm
        const double tight = farthest(Z.ellipsoid("outer:norm"));
        check(tight <= 1.0 + 1e-9 && tight >= 1.0 - 1e-6, b + ": outer:norm holds and touches");
        check(farthest(Z.ellipsoid("outer:norm_bnd")) <= 1.0 + 1e-9, b + ": outer:norm_bnd holds");
        check(Z.contains(Z.ellipsoid("inner:norm").rand_point(40, "extreme", rng), "exact", 1e-7)
                  .all(),
              b + ": inner:norm lies in the zonotope");
    }
}

/// The exact methods for more generators than n: the octagon has circles; the others lie between
/// the norm-based ones; a zonotope that spans less than the space.
void exact_volumes(const std::string &b) {
    const double s = std::sqrt(0.5), r = 1.0 + std::sqrt(2.0);
    const Zonotope octagon(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {s, s}, {0.0, 1.0}, {-s, s}}));
    const Tensor I = Tensor::eye(2);
    check(close(octagon.ellipsoid("inner:exact").Q(), I * (r * r), 1e-5),
          b + ": the circle in the octagon of edge length 2");
    check(close(octagon.ellipsoid("outer:exact").Q(), I * (r * r + 1.0), 1e-5),
          b + ": the circle through its corners");
    Rng rng(2027);
    for (const int64_t n : {2, 3}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, n + 3);
        const Ellipsoid outer = Z.ellipsoid("outer:exact"), inner = Z.ellipsoid("inner:exact");
        check(outer.contains(Z, "exact", 1e-8) &&
                  outer.volume().item() <= Z.ellipsoid("outer:norm").volume().item(),
              b + ": outer: it holds the zonotope, not larger than by the norm");
        check(Z.contains(inner.rand_point(80, "extreme", rng), "exact", 1e-8).all() &&
                  inner.volume().item() >= Z.ellipsoid("inner:norm").volume().item(),
              b + ": inner: it lies in the zonotope, not smaller than by the norm");
    }
    // the segment from (-3, -3) to (3, 3) by two parallel generators
    const Zonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {2.0, 2.0}, {0.0, 0.0}}));
    for (const std::string method : {"outer:exact", "outer:norm", "inner:exact", "inner:norm"}) {
        check(close(flat.ellipsoid(method).Q(), {9, 9, 9, 9}, 1e-5), b + ": flat, " + method);
    }
}

/// The default with more generators than n, an unknown method and a batch are refused; the checks
/// off do not change a valid call.
void checks_and_their_switch() {
    const Zonotope many(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { many.ellipsoid("outer:bnd"); }, Error::wrong_value),
          "ellipsoid: more generators, the default needs a norm bound");
    check(test::raises([&] { many.ellipsoid("outer"); }, Error::wrong_value), "ellipsoid: method");
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid on = Z.ellipsoid();
    ChecksScope off(false);
    check(Z.ellipsoid().isequal(on), "ellipsoid: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        shape_matrix(b);
        norm_based(b);
        norm_based_corners(b);
        exact_volumes(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
