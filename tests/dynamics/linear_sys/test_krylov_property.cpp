// test_krylov_property - the Krylov subspaces and the sound Krylov reach against the exact flow
//
// On seeded random stable matrices (dense and sparse): the basis of a subspace is orthonormal and
// its error bound holds the 2-norm distance of |v| V e^{tH} e_1 to e^{tA} v at every time up to
// the horizon; the sets of reach with alg::Krylov (CORALean's reachKrylovSoundFloat), from a
// zonotope with a set of inputs that change at every step, hold the exact states at the time
// points and inside the steps, also through an output matrix and a sparse A; so do those of fast
// rotations driven by a constant input (the curvature, #605).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// PROPERTY: contDynamics/@linearSys/private/priv_reach_krylov.m
// PROPERTY: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// PROPERTY: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// PROPERTY: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m
// PROPERTY: contDynamics/@linearSys/private/priv_inputSolution_Krylov.m
// PROPERTY: contDynamics/@linearSys/private/priv_krylov_R_uTrans.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random stable matrix: -2 I plus a random matrix of entries below 0.6 / sqrt(n) (the norm of
/// the random part is below 1.2).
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

/// The 2-norm of a tensor.
double norm2(const Tensor &x) { return std::sqrt(x.square().sum().item()); }

/// The matrix exponential of the integrator system [A u; 0 0] t applied to e_{n+1}, state rows: the
/// solution of x' = A x + u from 0 at time t.
Tensor flow_of_input(const Tensor &A, const Tensor &u, double t) {
    const int64_t n = A.shape()[0];
    const Tensor top = Tensor::concat({A, u.reshape({n, 1})}, -1);
    const Tensor M = Tensor::concat({top, A.zeros_like({1, n + 1})}, -2);
    return (M * t).expm().slice(-1, n, n + 1).slice(-2, 0, n).reshape({n});
}

/// The support of a zonotope in a host direction.
double support(const Zonotope &Z, const std::vector<double> &d) { return test::support(Z, d); }

double along(const std::vector<double> &d, const Tensor &x) {
    const std::vector<double> v = x.data();
    double s = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        s += d[i] * v[i];
    }
    return s;
}

/// The scale of a start vector is its norm bit for bit, also where the squares underflow (up to
/// the rounding), 1 for the vector 0 and NaN for a vector with NaN; v(1) then has the length 1.
void start_norm(Rng &rng) {
    for (const double size : {1.0, 1e-150, 1e-170, 1e-300}) {
        std::vector<double> x(6);
        rng.uniform(x.data(), 6, -1.0, 1.0);
        std::vector<double> small = x;
        for (double &v : small) {
            v *= size;
        }
        const double nu = priv_krylov_start_norm(small), norm = priv_krylov_norm_up(small);
        check(size < 1e-162 ? norm == 0.0 : nu == norm, "start norm: the norm where it is not 0");
        check(std::abs(nu / size / priv_krylov_norm_up(x) - 1.0) < 1e-14, "start norm: scaled");
        const std::vector<double> v = priv_arnoldi_start(small).V[0];
        check(std::abs(priv_krylov_norm_up(v) - 1.0) < 1e-14, "start norm: a unit vector");
    }
    check(priv_krylov_start_norm({0.0, 0.0}) == 1.0, "start norm: the vector 0");
    check(std::isnan(priv_krylov_start_norm({1.0, std::numeric_limits<double>::quiet_NaN()})),
          "start norm: a vector with NaN");
}

/// The basis is orthonormal and the bound holds the distance to the exact flow, dense and sparse.
void subspace_bound(Rng &rng) {
    for (int rep = 0; rep < 4; ++rep) {
        const int64_t n = 10 + 6 * rep;
        const Tensor A = stable_matrix(rng, n);
        const LinearSys sys = rep % 2 == 0
                                  ? LinearSys(A, Tensor::zeros({n, 1}))
                                  : LinearSys(SparseMatrix::from_dense(A), Tensor::zeros({n, 1}));
        const HostMatVec M = priv_state_matvec(sys);
        const std::vector<double> v = rng.normal(size_t(n), 1.0);
        const double t_final = 1.0;
        // the order search, then the basis of the order found
        const KrylovSearch found =
            priv_krylov_search(M, v, 1, 5, t_final, 1e-8, n, kKrylovSquarings, machine_eps());
        const int64_t k = found.order;
        const auto [Vh, Hh] = priv_krylov_basis(found.state, n, k);
        const Tensor V = Tensor::from_data(Vh, {n, k}), H = Tensor::from_data(Hh, {k, k});
        check(found.ok && k >= 1 && k <= n, "subspace: the order is found");
        check(test::close(V.matrix_transpose().matmul(V), Tensor::eye(k), 1e-6),
              "subspace: the basis is orthonormal (Arnoldi, to 1e-6 at full order)");
        // the norm of the start vector
        double start = 0;
        for (const double x : v) {
            start += x * x;
        }
        check(std::abs(found.state.nu - std::sqrt(start)) < 1e-12,
              "subspace: the norm of the start vector");
        // the exact flow against the approximation at every time
        const Tensor e1 = Tensor::eye(k).slice(-1, 0, 1);
        const Tensor vec = Tensor::from_data(v, {n});
        bool within = true;
        double worst = 0;
        for (int s = 0; s <= 10; ++s) {
            const double t = t_final * s / 10.0;
            const Tensor exact = (A * t).expm().matmul(vec.reshape({n, 1})).reshape({n});
            const Tensor approx =
                (V.matmul((H * t).expm().matmul(e1)) * found.state.nu).reshape({n});
            worst = std::max(worst, norm2(exact - approx));
            within = within && norm2(exact - approx) <= found.bound + 1e-12;
        }
        check(within, "subspace: the exact flow is within the bound " +
                          std::to_string(found.bound) + ", off by " + std::to_string(worst));
    }
}

/// reach with alg::Krylov holds the exact states of inputs that change at every step.
void reach_holds_the_exact_states(Rng &rng) {
    for (int rep = 0; rep < 3; ++rep) {
        const int64_t n = 8 + 4 * rep;
        const Tensor A = stable_matrix(rng, n);
        const LinearSys sys(A, Tensor::eye(n));
        const Zonotope X0(Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n}),
                          Tensor::from_data(rng.uniform(size_t(3 * n), -0.3, 0.3), {3, n}));
        const Zonotope U(Tensor::from_data(rng.uniform(size_t(n), -0.2, 0.2), {n}),
                         Tensor::from_data(rng.uniform(size_t(2 * n), -0.2, 0.2), {2, n}));
        const double dt = 0.1;
        const int steps = 8;
        const ReachSet<> R =
            sys.reach({.initial_set = X0, .input_set = U, .t_final = steps * dt},
                      alg::Krylov{.time_step = dt, .krylov_error = 1e-8, .krylov_step = 5});
        check(int(R.time_point.size()) == steps + 1 && int(R.time_interval.size()) == steps,
              "reach: the number of steps");
        const std::vector<double> c0 = X0.center().data(), g0 = X0.generators().data(),
                                  cu = U.center().data(), gu = U.generators().data();
        double worst = 1e9;
        for (int s = 0; s < 6; ++s) {
            // a start point of X0 and, at every step, another constant input of U
            std::vector<double> x = c0;
            const std::vector<double> b0 = rng.uniform(3, -1.0, 1.0);
            for (int g = 0; g < 3; ++g) {
                for (int64_t i = 0; i < n; ++i) {
                    x[size_t(i)] += b0[size_t(g)] * g0[size_t(g * n + i)];
                }
            }
            Tensor state = Tensor::from_data(x, {n});
            const std::vector<double> d = rng.normal(size_t(n), 1.0);
            worst = std::min(worst, support(R.time_point[0], d) - along(d, state));
            for (int k = 0; k < steps; ++k) {
                std::vector<double> u = cu;
                const std::vector<double> bu = rng.uniform(2, -1.0, 1.0);
                for (int g = 0; g < 2; ++g) {
                    for (int64_t i = 0; i < n; ++i) {
                        u[size_t(i)] += bu[size_t(g)] * gu[size_t(g * n + i)];
                    }
                }
                const Tensor ut = Tensor::from_data(u, {n});
                // the state in the middle of the step and at its end, from the start of the step
                const Tensor Edt = (A * dt).expm(), Emid = (A * (dt / 2)).expm();
                const Tensor mid =
                    Emid.matmul(state.reshape({n, 1})).reshape({n}) + flow_of_input(A, ut, dt / 2);
                state = Edt.matmul(state.reshape({n, 1})).reshape({n}) + flow_of_input(A, ut, dt);
                worst = std::min({worst, support(R.time_point[size_t(k) + 1], d) - along(d, state),
                                  support(R.time_interval[size_t(k)], d) - along(d, mid)});
            }
        }
        check(worst >= -1e-8, "reach: an exact state left the sets by " + std::to_string(-worst));
    }
}

/// reach with alg::Krylov through an output matrix and an input matrix, A sparse: the outputs C x
/// of inputs B u that change at every step are in the sets at the time points and inside the steps.
void reach_through_outputs(Rng &rng) {
    for (int rep = 0; rep < 3; ++rep) {
        const int64_t n = 10 + 5 * rep, m = 2, p = 3;
        const Tensor A = stable_matrix(rng, n);
        const Tensor B = Tensor::from_data(rng.uniform(size_t(n * m), -1.0, 1.0), {n, m});
        const Tensor C = Tensor::from_data(rng.uniform(size_t(p * n), -1.0, 1.0), {p, n});
        const LinearSys sys(SparseMatrix::from_dense(A), B, C);
        const Zonotope X0(Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n}),
                          Tensor::from_data(rng.uniform(size_t(2 * n), -0.2, 0.2), {2, n}));
        const Zonotope U(Tensor::from_data(rng.uniform(size_t(m), -0.5, 0.5), {m}),
                         Tensor::from_data(rng.uniform(size_t(m * m), -0.3, 0.3), {m, m}));
        // the sets of reach through the output and the input matrix
        const double dt = 0.05;
        const int steps = 12;
        const ReachSet<> R =
            sys.reach({.initial_set = X0, .input_set = U, .t_final = steps * dt},
                      alg::Krylov{.time_step = dt, .krylov_error = 1e-9, .krylov_step = 4});
        check(R.time_point[1].dim() == p && R.time_interval[0].dim() == p,
              "outputs: the sets are the outputs'");
        const std::vector<double> c0 = X0.center().data(), g0 = X0.generators().data(),
                                  cu = U.center().data(), gu = U.generators().data();
        const Tensor Edt = (A * dt).expm(), Emid = (A * (dt / 2)).expm();
        double worst = 1e9;
        for (int s = 0; s < 6; ++s) {
            // a start point of X0, then at every step another constant input of U
            std::vector<double> x = c0;
            const std::vector<double> b0 = rng.uniform(2, -1.0, 1.0);
            for (int g = 0; g < 2; ++g) {
                for (int64_t i = 0; i < n; ++i) {
                    x[size_t(i)] += b0[size_t(g)] * g0[size_t(g * n + i)];
                }
            }
            Tensor state = Tensor::from_data(x, {n});
            const std::vector<double> d = rng.normal(size_t(p), 1.0);
            for (int k = 0; k < steps; ++k) {
                // another input of U, the state in the middle and at the end of the step
                std::vector<double> u = cu;
                const std::vector<double> bu = rng.uniform(size_t(m), -1.0, 1.0);
                for (int64_t g = 0; g < m; ++g) {
                    for (int64_t i = 0; i < m; ++i) {
                        u[size_t(i)] += bu[size_t(g)] * gu[size_t(g * m + i)];
                    }
                }
                const Tensor Bu = B.matmul(Tensor::from_data(u, {m, 1})).reshape({n});
                const Tensor mid =
                    Emid.matmul(state.reshape({n, 1})).reshape({n}) + flow_of_input(A, Bu, dt / 2);
                state = Edt.matmul(state.reshape({n, 1})).reshape({n}) + flow_of_input(A, Bu, dt);
                const Tensor y = C.matmul(state.reshape({n, 1})).reshape({p});
                const Tensor ym = C.matmul(mid.reshape({n, 1})).reshape({p});
                worst = std::min({worst, support(R.time_point[size_t(k) + 1], d) - along(d, y),
                                  support(R.time_interval[size_t(k)], d) - along(d, ym)});
            }
        }
        check(worst >= -1e-8,
              "outputs: an exact output left the sets by " + std::to_string(-worst));
    }
}

/// The time-interval sets of fast rotations with a constant input hold the exact states in the
/// middle of every step (the curvature of the constant input, #605): the witness of the issue, then
/// seeded random rotations; the input set is a point.
void reach_of_fast_rotations(Rng &rng) {
    for (int rep = 0; rep < 5; ++rep) {
        // the witness of the issue (rep 0), then random systems of 3 to 6 states
        const int64_t n = rep == 0 ? 2 : 2 + rep;
        Tensor A, x0c, x0g, uc, ug;
        if (rep == 0) {
            A = Tensor::from_data({-0.1, -6.0, 6.0, -0.1}, {2, 2});
            x0c = Tensor::zeros({2});
            x0g = Tensor::zeros({0, 2});
            uc = Tensor::from_data({1.0, 0.0}, {2});
            ug = Tensor::zeros({0, 2});
        } else {
            // a skew-symmetric matrix of Frobenius norm 8 minus a small damping
            std::vector<double> a = rng.normal(size_t(n * n), 1.0);
            std::vector<double> sk(size_t(n * n), 0.0);
            double fro = 0;
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    sk[size_t(i * n + j)] = a[size_t(i * n + j)] - a[size_t(j * n + i)];
                    fro += sk[size_t(i * n + j)] * sk[size_t(i * n + j)];
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    sk[size_t(i * n + j)] *= 8.0 / std::sqrt(fro);
                }
                sk[size_t(i * n + i)] -= 0.1;
            }
            A = Tensor::from_data(sk, {n, n});
            x0c = Tensor::from_data(rng.uniform(size_t(n), -0.5, 0.5), {n});
            x0g = Tensor::from_data(rng.uniform(size_t(2 * n), -0.2, 0.2), {2, n});
            uc = Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n});
            ug = Tensor::zeros({0, n});
        }
        const Zonotope X0(x0c, x0g), U(uc, ug);
        // the sets of reach from the start set, with the point input
        const LinearSys sys(A, Tensor::eye(n));
        const double dt = 0.05;
        const int steps = 10;
        const ReachSet<> R =
            sys.reach({.initial_set = X0, .input_set = U, .t_final = steps * dt},
                      alg::Krylov{.time_step = dt, .krylov_error = 1e-8, .krylov_step = 5});
        const std::vector<double> c0 = X0.center().data(), g0 = X0.generators().data(),
                                  cu = U.center().data(), gu = U.generators().data();
        const int64_t m0 = X0.nr_generators(), mu = U.nr_generators();
        // exact states from sampled start points, at three times inside every step
        const Tensor Edt = (A * dt).expm();
        double worst = 1e9;
        for (int s = 0; s < 8; ++s) {
            std::vector<double> x = c0;
            const std::vector<double> b0 = rng.uniform(size_t(m0), -1.0, 1.0);
            for (int64_t g = 0; g < m0; ++g) {
                for (int64_t i = 0; i < n; ++i) {
                    x[size_t(i)] += b0[size_t(g)] * g0[size_t(g * n + i)];
                }
            }
            Tensor state = Tensor::from_data(x, {n});
            // the input is constant over the whole run, as CORA's uTrans is
            std::vector<double> u = cu;
            const std::vector<double> bu = rng.uniform(size_t(mu), -1.0, 1.0);
            for (int64_t g = 0; g < mu; ++g) {
                for (int64_t i = 0; i < n; ++i) {
                    u[size_t(i)] += bu[size_t(g)] * gu[size_t(g * n + i)];
                }
            }
            const Tensor ut = Tensor::from_data(u, {n});
            const std::vector<double> d = rng.normal(size_t(n), 1.0);
            for (int k = 0; k < steps; ++k) {
                for (const double frac : {0.25, 0.5, 0.75}) {
                    const Tensor mid =
                        (A * (frac * dt)).expm().matmul(state.reshape({n, 1})).reshape({n}) +
                        flow_of_input(A, ut, frac * dt);
                    worst = std::min(worst, support(R.time_interval[size_t(k)], d) - along(d, mid));
                }
                state = Edt.matmul(state.reshape({n, 1})).reshape({n}) + flow_of_input(A, ut, dt);
                worst = std::min(worst, support(R.time_point[size_t(k) + 1], d) - along(d, state));
            }
        }
        check(worst >= -1e-7, "fast rotation: an exact state left the sets by " +
                                  std::to_string(-worst) + " (system " + std::to_string(rep) + ")");
    }
}

/// A step too large for the correction series (a rotation by 50 rad) raises: no set without proof.
void no_result_raises() {
    const LinearSys sys(Tensor({{0.0, 50.0}, {-50.0, 0.0}}), Tensor::zeros({2, 1}));
    const Zonotope X0(Tensor::from_data({1.0, 0.0}, {2}), Tensor::zeros({0, 2}));
    check(
        test::raises(
            [&] { sys.reach({.initial_set = X0, .t_final = 1.0}, alg::Krylov{.time_step = 1.0}); },
            Error::not_converged, "has no result"),
        "reach: a step the proven algorithm has no result for raises");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(34);
    subspace_bound(rng);
    start_norm(rng);
    reach_through_outputs(rng);
    reach_holds_the_exact_states(rng);
    reach_of_fast_rotations(rng);
    no_result_raises();
    return test::finish("krylov property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
