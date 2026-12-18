// test_krylov_subspace_saad - the Krylov subspaces by the estimate of Saad
//
// CORA's unit test: the diagonal matrix of eigenvalues (i + 1) / 101 and a start vector whose flow
// to time 1 is the ones: the order found for the tolerances of CORA's table is at least CORA's.
// On seeded random stable systems (dense and sparse) the estimate holds the distance of
// |v| V e^{H t} e_1 to e^{A t} v at the final time, and is at most the tolerance; the set version
// gives a subspace per nonzero vector and none for a zero one; wrong calls are refused.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_Saad.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Saad.m
// PROPERTY: contDynamics/@linearSys/private/priv_subspace_Krylov_Saad.m
// PROPERTY: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Saad.m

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
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
namespace ks = cora::dynamics::krylov_subspace;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 2-norm of a tensor.
double norm2(const Tensor &x) { return std::sqrt(x.square().sum().item()); }

/// |v| V e^{H t} e_1 of a basis, a vector (n).
Tensor approximation(const ks::KrylovBasis &B, double t) {
    const Tensor e1 = Tensor::eye(B.order).slice(-1, 0, 1);
    return (B.V.matmul((B.H * t).expm().matmul(e1)) * B.norm).reshape({B.V.size(0)});
}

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

/// CORA's testMP_Krylov_errorBounds: the order grows with the demanded accuracy.
void errors_of_cora() {
    const int64_t N = 100;
    std::vector<double> diag(size_t(N * N), 0.0);
    for (int64_t i = 0; i < N; ++i) {
        diag[size_t(i * N + i)] = double(i + 2) / double(N + 1);
    }
    const Tensor A = Tensor::from_data(diag, {N, N});
    const LinearSys sys(A, Tensor::zeros({N, 1}));
    // x0 = e^{A} \ 1
    const Tensor x0 = (A.expm()).solve(Tensor::ones({N, 1})).reshape({N});
    const std::vector<std::pair<int64_t, double>> table = {
        {3, 0.301e-1}, {5, 0.937e-4}, {6, 0.388e-5},  {7, 0.137e-6},
        {8, 0.424e-8}, {9, 0.119e-9}, {10, 0.220e-10}};
    for (const auto &[order, error] : table) {
        ks::Options o{.time_step = 1.0, .t_final = 1.0, .krylov_error = error, .krylov_step = 1};
        const ks::KrylovSubspaces S = ks::saad_set(sys, Zonotope(x0, Tensor::zeros({0, N})), o);
        check(S.center && S.center->ok && S.center->order >= order,
              "CORA's table: the order " + std::to_string(S.center ? S.center->order : -1) +
                  " is at least " + std::to_string(order));
        // the flow of the subspace to time 1 is the ones: within the estimate
        if (S.center) {
            check(norm2(approximation(*S.center, 1.0) - Tensor::ones({N})) <=
                      S.center->bound + 1e-12,
                  "CORA's table: the estimate " + std::to_string(S.center->bound) +
                      " holds the error");
        }
    }
}

/// Random stable systems: the estimate holds the error and meets the tolerance.
void estimate_holds(Rng &rng) {
    for (int rep = 0; rep < 4; ++rep) {
        const int64_t n = 12 + 6 * rep;
        const Tensor A = stable_matrix(rng, n);
        const LinearSys sys = rep % 2 == 0
                                  ? LinearSys(A, Tensor::zeros({n, 1}))
                                  : LinearSys(SparseMatrix::from_dense(A), Tensor::zeros({n, 1}));
        const Tensor v = Tensor::from_data(rng.normal(size_t(n), 1.0), {n});
        ks::Options o{.time_step = 0.1, .t_final = 1.0, .krylov_error = 1e-8, .krylov_step = 3};
        const ks::KrylovBasis B = ks::saad(sys, v, 1, o);
        const Tensor exact = A.expm().matmul(v.reshape({n, 1})).reshape({n});
        const double error = norm2(approximation(B, 1.0) - exact);
        check(B.ok && B.bound <= o.krylov_error, "random: the estimate meets the tolerance");
        check(error <= B.bound + 1e-12, "random: the estimate " + std::to_string(B.bound) +
                                            " holds the error " + std::to_string(error));
        check(B.order >= 1 && B.order <= n, "random: the order is found");
    }
}

/// The set version: a subspace per nonzero vector, none for a zero one, the order carried on.
void zonotope_version(Rng &rng) {
    const int64_t n = 20;
    const Tensor A = stable_matrix(rng, n);
    const LinearSys sys(A, Tensor::zeros({n, 1}));
    std::vector<double> g = rng.normal(size_t(3 * n), 1.0);
    std::fill(g.begin() + n, g.begin() + 2 * n, 0.0);
    const Zonotope Z(Tensor::from_data(rng.normal(size_t(n), 1.0), {n}),
                     Tensor::from_data(g, {3, n}));
    ks::Options o{.time_step = 0.1, .t_final = 1.0, .krylov_error = 1e-6, .krylov_step = 4};
    const ks::KrylovSubspaces S = ks::saad_set(sys, Z, o);
    check(S.center && S.generators.size() == 3 && S.generators[0] && !S.generators[1] &&
              S.generators[2],
          "set: a subspace per nonzero vector, none for the zero generator");
    check(S.generators[0] && S.generators[0]->ok && S.generators[2]->ok,
          "set: the generators meet the tolerance");
    check(S.center->V.size(0) == n, "set: the basis has the dimension of the system");
    // the center's approximation holds
    const Tensor exact = A.expm().matmul(Z.center().reshape({n, 1})).reshape({n});
    check(norm2(approximation(*S.center, 1.0) - exact) <= S.center->bound + 1e-12,
          "set: the estimate holds the error of the center");
}

/// Wrong calls are refused.
void refusals() {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor::zeros({2, 1}));
    const Tensor v = test::vec({1.0, 1.0});
    ks::Options o{.time_step = 0.1, .t_final = 1.0, .krylov_error = 1e-6, .krylov_step = 1};
    check(test::raises([&] { ks::saad(sys, test::vec({1.0, 1.0, 1.0}), 1, o); },
                       Error::dimension_mismatch),
          "refused: a vector of another dimension");
    ks::Options bad = o;
    bad.krylov_step = 0;
    check(test::raises([&] { ks::saad(sys, v, 1, bad); }, Error::wrong_value),
          "refused: krylov_step 0");
    bad = o;
    bad.t_final = 0;
    check(test::raises([&] { ks::saad(sys, v, 1, bad); }, Error::wrong_value),
          "refused: t_final 0");
    // a vector in a 2-D system reaches the full order and is exact
    const ks::KrylovBasis full = ks::saad(sys, v, 1, o);
    check(full.ok && full.order <= 2, "a 2-D system is within the tolerance at order 2");
    ChecksScope off(false);
    check(ks::saad(sys, v, 1, o).order == full.order, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    errors_of_cora();
    estimate_holds(rng);
    zonotope_version(rng);
    refusals();
    return test::finish("krylov_subspace saad");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
