// test_lin_prob_sys_noise_covariance - the covariance that the noise adds
//
//   HAND       x' = a x + c w: c^2 (e^(2 a t) - 1) / (2 a), also for a > 0 and a = 0; the double
//              integrator, whose A is singular; a rotation, whose eigenvalues have the sum 0
//   STATED PROPERTY  N(s + t) = N(t) + e^(A t) N(s) e^(A' t); N(t) solves N' = A N + N A' + C C'
//   ERROR      a negative time

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/private/priv_inputSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// N(t) of x' = a x + 2 w.
double aux_scalar(double a, double t) {
    return LinProbSys(Tensor({{a}}), std::nullopt, Tensor({{2.0}})).noise_covariance(t).item();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const double a : {1.0, -1.0, 30.0}) {
        const double exact = 4 * (std::exp(2 * a) - 1) / (2 * a);
        check(std::abs(aux_scalar(a, 1) - exact) <= 1e-12 * exact, "the closed form");
    }
    check(close(aux_scalar(0, 0.5), 2.0) && close(aux_scalar(1, 0), 0.0), "a = 0, and t = 0");
    // the double integrator with noise on the velocity, and a rotation
    const LinProbSys integrator(Tensor({{0.0, 1.0}, {0.0, 0.0}}), std::nullopt,
                                Tensor({{0.0}, {1.0}}));
    const double t = 3;
    check(close(integrator.noise_covariance(t), {t * t * t / 3, t * t / 2, t * t / 2, t}),
          "a singular A");
    const LinProbSys rotation(Tensor({{0.0, -2.0}, {2.0, 0.0}}));
    check(close(rotation.noise_covariance(t), {t, 0.0, 0.0, t}), "eigenvalues of the sum 0");
    // the equation of the covariance, by a central difference
    const Tensor A({{-1.0, -4.0}, {4.0, -1.5}});
    const LinProbSys sys(A, std::nullopt, Tensor({{0.7, 0.2}, {0.0, 0.7}}));
    const double h = 1e-5;
    const Tensor N = sys.noise_covariance(0.8), CC = sys.C().matmul(sys.C().matrix_transpose());
    const Tensor rate =
        (sys.noise_covariance(0.8 + h) - sys.noise_covariance(0.8 - h)) * (1 / (2 * h));
    check(close(rate, A.matmul(N) + N.matmul(A.matrix_transpose()) + CC, 1e-7),
          "the equation of the covariance");
    const Tensor F = (A * 0.3).expm();
    check(close(sys.noise_covariance(0.8),
                sys.noise_covariance(0.3) +
                    F.matmul(sys.noise_covariance(0.5)).matmul(F.matrix_transpose()),
                1e-12),
          "two times add");
    check(test::raises([&] { sys.noise_covariance(-1); }, Error::wrong_value),
          "refused: a negative time");
    ChecksScope off(false);
    check(close(aux_scalar(0, 1), 4.0), "valid with checks off");
    return test::finish("lin_prob_sys noise_covariance");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
