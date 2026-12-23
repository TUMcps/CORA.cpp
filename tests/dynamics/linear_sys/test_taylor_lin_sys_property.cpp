// test_taylor_lin_sys_property - the Taylor cache against the exact matrix functions
//
// On seeded random matrices, the cached powers of A are the matrix products and the parts add up to
// them, e^{A dt} is the series' limit (A e^{A dt} = e^{A dt} A and e^{-A dt} e^{A dt} = I), A^-1 is
// the inverse, the closed form of the integral is given only where it is accurate, and, the
// defining property of the correction matrices, the exact deviation of the flow from its chord,
// e^{A tau} - (1 - tau/dt) I - (tau/dt) e^{A dt} (state) and the same for the integral of the flow
// (input), lies in F and G for every tau in [0, dt].

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/global/taylor_lin_sys

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random (n, n) matrix of entries in [-scale, scale].
Tensor random_matrix(Rng &rng, int64_t n, double scale) {
    return Tensor::from_data(rng.uniform(size_t(n * n), -scale, scale), {n, n});
}

/// The largest entry of |a - b|.
double gap(const Tensor &a, const Tensor &b) { return (a - b).abs().max().item(); }

/// Whether every entry of T lies in the interval matrix M, up to tol.
bool inside(const sets::Interval &M, const Tensor &T, double tol) {
    return (M.inf() - T).max().item() <= tol && (T - M.sup()).max().item() <= tol;
}

/// The integral of e^{A s} over [0, t]: the top right block of the exponential of [A I; 0 0] t.
Tensor flow_integral(const Tensor &A, double t) {
    const int64_t n = A.shape()[0];
    const Tensor top = Tensor::concat({A, Tensor::eye(n)}, -1);
    const Tensor M = Tensor::concat({top, A.zeros_like({n, 2 * n})}, -2);
    return (M * t).expm().slice(-2, 0, n).slice(-1, n, 2 * n);
}

/// The powers, their signed parts and the inverse of the cache.
void powers_and_parts(Rng &rng) {
    for (const int64_t n : {2, 4}) {
        const Tensor A = random_matrix(rng, n, 1.0);
        TaylorLinSys taylor(A);
        Tensor power = A;
        for (int i = 1; i <= 6; ++i) {
            if (i > 1) {
                power = power.matmul(A);
            }
            check(gap(taylor.Apower(i), power) < 1e-12,
                  "A^i is the product at i = " + std::to_string(i));
            // the positive and the negative part add up to the power and have their signs
            check(gap(taylor.Apos(i) + taylor.Aneg(i), power) == 0.0, "Apos + Aneg = A^i");
            check(taylor.Apos(i).min().item() >= 0 && taylor.Aneg(i).max().item() <= 0,
                  "the signs of the parts");
        }
        // dt^i / i! agrees with the closed form, in any order of the calls
        const double dt = rng.uniform(0.05, 1.5);
        double fact = 1;
        for (int i = 1; i <= 8; ++i) {
            fact *= i;
            check(test::close(taylor.dtoverfac(dt, i), std::pow(dt, i) / fact, 1e-13), "dt^i / i!");
        }
        // the inverse
        const std::optional<Tensor> inv = taylor.Ainv();
        check(inv && gap(inv->matmul(A), Tensor::eye(n)) < 1e-9, "A^-1 A = I");
    }
    // a singular matrix has no inverse
    TaylorLinSys singular(Tensor::from_data({1.0, 2.0, 2.0, 4.0}, {2, 2}));
    check(!singular.Ainv().has_value(), "a singular matrix has no inverse");
}

/// The closed form of the integral is given only where it is accurate: for random matrices with one
/// singular value from 1 down to 1e-16 it is the integral of the block exponential, and none near
/// the singular ones.
void closed_integral(Rng &rng) {
    int given = 0, refused = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const int64_t n = 2 + trial % 3;
        const double small = std::pow(10.0, -double(trial % 17)), dt = rng.uniform(0.005, 0.5);
        // the last column times `small`, in a random basis
        const Tensor S = random_matrix(rng, n, 1.0) + Tensor::eye(n) * 2.0;
        std::vector<double> d(std::size_t(n * n), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            d[std::size_t(i * n + i)] = i == n - 1 ? small : rng.uniform(0.5, 2.0);
        }
        const Tensor A = S.matmul(Tensor::from_data(d, {n, n})).matmul(S.inv());
        TaylorLinSys taylor(A);
        const std::optional<Tensor> M = taylor.closed_integral(dt);
        if (M) {
            ++given;
            check(gap(*M, flow_integral(A, dt)) <= 1e-8 * dt, "the closed form is accurate");
        } else {
            ++refused;
            check(small < 1e-2, "a well-conditioned A has the closed form");
        }
    }
    check(given > 10 && refused > 10, "the closed form: given and refused");
    TaylorLinSys singular(Tensor::from_data({1.0, 2.0, 2.0, 4.0}, {2, 2}));
    check(!singular.closed_integral(0.1).has_value(), "a singular matrix has no closed form");
}

/// e^{A dt}: the semigroup, the commutation with A, and the cache by step size.
void exponential(Rng &rng) {
    const Tensor A = random_matrix(rng, 3, 1.0);
    TaylorLinSys taylor(A);
    const double dt = rng.uniform(0.1, 1.0);
    const Tensor E = taylor.e_adt(dt);
    check(gap(E.matmul(taylor.e_adt(-dt)), Tensor::eye(3)) < 1e-10, "e^{A dt} e^{-A dt} = I");
    check(gap(A.matmul(E), E.matmul(A)) < 1e-12, "A commutes with e^{A dt}");
    check(gap(taylor.e_adt(2 * dt), E.matmul(E)) < 1e-10, "e^{2 A dt} = (e^{A dt})^2");
    // only the step size itself is the same entry; a value inserted is read back
    check(taylor.read_e_adt(dt).has_value() && !taylor.read_e_adt(dt * (1 + 1e-12)).has_value(),
          "the step size is matched exactly");
    check(!taylor.read_e_adt(2.5 * dt).has_value(), "a new step size is not cached");
    taylor.insert_e_adt(2.5 * dt, E);
    check(gap(*taylor.read_e_adt(2.5 * dt), E) == 0.0, "an inserted value is read back");
}

/// The correction matrices hold the deviation of the flow from its chord at every tau.
void correction_matrices(Rng &rng) {
    for (int rep = 0; rep < 5; ++rep) {
        const Tensor A = random_matrix(rng, 3, 1.0);
        TaylorLinSys taylor(A);
        const double dt = rng.uniform(0.05, 0.8);
        const std::optional<sets::Interval> F = taylor.F(dt), G = taylor.G(dt);
        check(F.has_value() && G.has_value(), "the sums of the correction matrices converge");
        if (!F || !G) {
            continue;
        }
        const Tensor Edt = (A * dt).expm(), Gdt = flow_integral(A, dt);
        bool in_F = true, in_G = true;
        for (int s = 1; s < 10; ++s) {
            const double tau = dt * s / 10.0;
            const Tensor chord = Tensor::eye(3) * (1 - tau / dt) + Edt * (tau / dt);
            in_F = in_F && inside(*F, (A * tau).expm() - chord, 1e-12);
            in_G = in_G && inside(*G, flow_integral(A, tau) - Gdt * (tau / dt), 1e-12);
        }
        check(in_F, "the deviation of e^{A tau} from its chord lies in F");
        check(in_G, "the deviation of the input integral from its chord lies in G");
        // the sums are what a second call returns, from the cache
        check(gap(taylor.F(dt)->inf(), F->inf()) == 0.0 &&
                  gap(taylor.G(dt)->sup(), G->sup()) == 0.0,
              "a step size is cached");
    }
    // a matrix that grows too fast has no sum that converges within 75 terms
    TaylorLinSys wild(Tensor::from_data({40.0, 0.0, 0.0, 40.0}, {2, 2}));
    check(!wild.F(1.0).has_value(), "the sum of F does not converge for dt ||A|| = 40");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(21);
    powers_and_parts(rng);
    closed_integral(rng);
    exponential(rng);
    correction_matrices(rng);
    return test::finish("taylor_lin_sys property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
