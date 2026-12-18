// test_krylov_subspace_exponential - a zonotope propagated over a step in Krylov subspaces
//
// With the order of the system the map is exact: e^{A dt} c for the center, e^{A dt} g for every
// generator, and no error box. With a smaller order, on seeded random stable systems (dense and
// sparse), the exact set e^{A dt} Z lies in the set with the error box: its center and generators
// differ from the exact ones by at most the box in every coordinate; wrong calls are refused.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_exponential_Krylov.m
// PROPERTY: contDynamics/@linearSys/private/priv_exponential_Krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
namespace ks = cora::dynamics::krylov_subspace;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random stable matrix: -2 I plus a random matrix of entries below 0.6 / sqrt(n).
Tensor stable_matrix(Rng &rng, int64_t n) {
    std::vector<double> a = rng.uniform(size_t(n * n), -0.6, 0.6);
    for (double &v : a) {
        v /= std::sqrt(double(n));
    }
    for (int64_t i = 0; i < n; ++i) {
        a[size_t(i * n + i)] -= 2.0;
    }
    return Tensor::from_data(a, {n, n});
}

/// A random zonotope of dimension n with three generators, the second zero.
Zonotope random_set(Rng &rng, int64_t n) {
    std::vector<double> g = rng.normal(size_t(3 * n), 1.0);
    std::fill(g.begin() + n, g.begin() + 2 * n, 0.0);
    return Zonotope(Tensor::from_data(rng.normal(size_t(n), 1.0), {n}),
                    Tensor::from_data(g, {3, n}));
}

/// The largest entry of |a - b|.
double distance(const Tensor &a, const Tensor &b) { return (a - b).abs().max().item(); }

/// At the order of the system the map is exact.
void full_order_is_exact(Rng &rng) {
    const int64_t n = 8;
    const Tensor A = stable_matrix(rng, n);
    const LinearSys sys(A, Tensor::zeros({n, 1}));
    const Zonotope Z = random_set(rng, n);
    const double dt = 0.3;
    const ks::KrylovExponential E = ks::exponential(sys, Z, dt, n);
    const Tensor Edt = (A * dt).expm();
    check(distance(E.set.center(), Edt.matmul(Z.center().reshape({n, 1})).reshape({n})) < 1e-9,
          "full order: the center is e^{A dt} c");
    const Tensor G = E.set.generators().slice(-2, 0, 3);
    check(distance(G, Z.generators().matmul(Edt.matrix_transpose())) < 1e-9,
          "full order: the generators are e^{A dt} g");
    check(E.error.generators().abs().max().item() < 1e-8, "full order: the error box is tiny");
}

/// At a lower order the error box holds the difference to the exact flow.
void error_box_holds(Rng &rng) {
    for (int rep = 0; rep < 4; ++rep) {
        const int64_t n = 20 + 5 * rep;
        const Tensor A = stable_matrix(rng, n);
        const LinearSys sys = rep % 2 == 0
                                  ? LinearSys(A, Tensor::zeros({n, 1}))
                                  : LinearSys(SparseMatrix::from_dense(A), Tensor::zeros({n, 1}));
        const Zonotope Z = random_set(rng, n);
        const double dt = 0.2;
        const ks::KrylovExponential E = ks::exponential(sys, Z, dt, 4);
        const Tensor Edt = (A * dt).expm();
        const double radius = E.error.generators().abs().max().item();
        const Tensor exact_center = Edt.matmul(Z.center().reshape({n, 1})).reshape({n});
        check(distance(E.set.center(), exact_center) <= radius + 1e-12,
              "box: the center is within the box " + std::to_string(radius));
        const Tensor exact_generators = Z.generators().matmul(Edt.matrix_transpose());
        check(distance(E.set.generators().slice(-2, 0, 3), exact_generators) <= radius + 1e-12,
              "box: the generators are within the box");
        check(E.error.nr_generators() == n, "box: a generator per state");
    }
}

/// Wrong calls are refused.
void refusals() {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor::zeros({2, 1}));
    const Zonotope Z(test::vec({1.0, 1.0}), Tensor({{1.0, 0.0}}));
    check(test::raises([&] { ks::exponential(sys, Z, 0.0, 2); }, Error::wrong_value),
          "refused: time_step 0");
    check(test::raises([&] { ks::exponential(sys, Z, 0.1, 0); }, Error::wrong_value),
          "refused: order 0");
    const Zonotope bad(test::vec({1.0, 1.0, 1.0}), Tensor({{1.0, 0.0, 0.0}}));
    check(test::raises([&] { ks::exponential(sys, bad, 0.1, 2); }, Error::dimension_mismatch),
          "refused: a set of another dimension");
    const ks::KrylovExponential on = ks::exponential(sys, Z, 0.1, 2);
    ChecksScope off(false);
    check(distance(ks::exponential(sys, Z, 0.1, 2).set.center(), on.set.center()) == 0.0,
          "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    full_order_is_exact(rng);
    error_box_holds(rng);
    refusals();
    return test::finish("krylov_subspace exponential");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
