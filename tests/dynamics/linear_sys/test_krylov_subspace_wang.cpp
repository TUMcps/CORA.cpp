// test_krylov_subspace_wang - the Krylov subspaces by the integral estimate of Wang and Ye
//
// On seeded random systems (dense and sparse, stable and growing) the estimate is within the
// tolerance and the distance of |v| V e^{H t} e_1 to e^{A t} v at the final time is within a small
// multiple of it (the estimate sums the integrand at the right end points of a grid); the order
// grows with the demanded accuracy; wrong calls are refused.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Wang.m
// PROPERTY: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Wang.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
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

/// The diagonal matrix of CORA's test: the order grows as the tolerance shrinks, the error is held.
void order_grows_with_accuracy() {
    const int64_t N = 100;
    std::vector<double> diag(size_t(N * N), 0.0);
    for (int64_t i = 0; i < N; ++i) {
        diag[size_t(i * N + i)] = double(i + 2) / double(N + 1);
    }
    const Tensor A = Tensor::from_data(diag, {N, N});
    const LinearSys sys(A, Tensor::zeros({N, 1}));
    const Tensor x0 = A.expm().solve(Tensor::ones({N, 1})).reshape({N});
    int64_t previous = 0;
    for (const double error : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10}) {
        ks::Options o{.time_step = 0.1, .t_final = 1.0, .krylov_error = error, .krylov_step = 1};
        const ks::KrylovBasis B = ks::wang(sys, x0, 1, o);
        check(B.ok && B.order >= previous,
              "diagonal: the order does not shrink with the tolerance");
        previous = B.order;
        check(norm2(approximation(B, 1.0) - Tensor::ones({N})) <= 10 * error + 1e-12,
              "diagonal: the error is within ten times the tolerance " + std::to_string(error));
    }
    check(previous >= 8, "diagonal: the order at 1e-10 is that of CORA's table or higher");
}

/// Random systems: the estimate meets the tolerance and the true error is close to it.
void estimate_holds(Rng &rng) {
    for (int rep = 0; rep < 4; ++rep) {
        const int64_t n = 12 + 6 * rep;
        Tensor A = stable_matrix(rng, n);
        if (rep >= 2) {
            A = A + Tensor::eye(n) * 2.5; // a growing system
        }
        const LinearSys sys = rep % 2 == 0
                                  ? LinearSys(A, Tensor::zeros({n, 1}))
                                  : LinearSys(SparseMatrix::from_dense(A), Tensor::zeros({n, 1}));
        const Tensor v = Tensor::from_data(rng.normal(size_t(n), 1.0), {n});
        ks::Options o{.time_step = 0.05, .t_final = 1.0, .krylov_error = 1e-8, .krylov_step = 3};
        const ks::KrylovBasis B = ks::wang(sys, v, 1, o);
        const Tensor exact = A.expm().matmul(v.reshape({n, 1})).reshape({n});
        const double error = norm2(approximation(B, 1.0) - exact);
        check(B.ok && B.bound <= o.krylov_error, "random: the estimate meets the tolerance");
        check(error <= 10 * o.krylov_error * std::max(1.0, norm2(exact)),
              "random: the error " + std::to_string(error) + " is close to the tolerance");
    }
}

/// Wrong calls are refused.
void refusals() {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor::zeros({2, 1}));
    const Tensor v = test::vec({1.0, 1.0});
    ks::Options o{.time_step = 0.1, .t_final = 1.0, .krylov_error = 1e-6, .krylov_step = 1};
    check(test::raises([&] { ks::wang(sys, test::vec({1.0, 1.0, 1.0}), 1, o); },
                       Error::dimension_mismatch),
          "refused: a vector of another dimension");
    ks::Options bad = o;
    bad.krylov_step = 0;
    check(test::raises([&] { ks::wang(sys, v, 1, bad); }, Error::wrong_value),
          "refused: krylov_step 0");
    bad = o;
    bad.t_final = 0;
    check(test::raises([&] { ks::wang(sys, v, 1, bad); }, Error::wrong_value),
          "refused: t_final 0");
    // a vector in a 2-D system reaches the full order and is exact
    const ks::KrylovBasis full = ks::wang(sys, v, 1, o);
    check(full.ok && full.order <= 2, "a 2-D system is within the tolerance");
    ChecksScope off(false);
    check(ks::wang(sys, v, 1, o).order == full.order, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    order_grows_with_accuracy();
    estimate_holds(rng);
    refusals();
    return test::finish("krylov_subspace wang");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
