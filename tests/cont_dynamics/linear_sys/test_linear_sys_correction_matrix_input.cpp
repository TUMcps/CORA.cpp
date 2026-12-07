// test_linear_sys_correction_matrix_input - the correction matrix G(A, dt, taylor_terms) of
//
// linear_sys against MATLAB CORA's `taylorMatrices`, and the properties it has whatever the
// numbers.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/taylorMatrices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/linear_sys_testing.h" // IWYU pragma: keep
#include "cont_dynamics/linear_sys/matlab_reference_inputs.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::lin;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double max_abs(const Tensor &t) {
    double m = 0.0;
    for (const double v : t.data()) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

void matches_matlab_cora(const std::string &b) {
    const matlab_reference::InputSystem &s = matlab_reference::standard_inputs();
    const Interval G = LinearSys(Tensor::from_data(s.A, {3, 3}), Tensor::from_data(s.B, {3, 2}))
                           .correction_matrix_input(s.time_step, s.taylor_terms);
    check(G.inf().shape() == std::vector<int64_t>({3, 3}), b + ": shape");
    check(close(G.inf(), s.G_inf, 1e-12), b + ": the lower bounds differ from MATLAB CORA");
    check(close(G.sup(), s.G_sup, 1e-12), b + ": the upper bounds differ from MATLAB CORA");
}

void is_zero_for_a_zero_system(const std::string &b) {
    const Interval G = LinearSys(Tensor::zeros({3, 3})).correction_matrix_input(0.1, 6);
    check(max_abs(G.inf()) == 0.0 && max_abs(G.sup()) == 0.0, b + ": G of A = 0 is zero");
}

/// For A = -a the integral of e^{-a s} u is 1 - e^{-a dt} over a; the chord of the trajectory
/// (time 0 to dt) lies above it by a bounded amount that G u must contain.
void encloses_the_curvature_of_a_scalar_system(const std::string &b) {
    const double a = 1.3, dt = 0.4;
    const Interval G = LinearSys(Tensor({{-a}})).correction_matrix_input(dt, 10);
    // x(t) = (1 - e^{-a t}) / a for u = 1 and x(0) = 0; the chord is t x(dt) / dt.
    double curvature = 0.0;
    for (int i = 0; i <= 100; ++i) {
        const double t = dt * i / 100.0;
        const double x = (1 - std::exp(-a * t)) / a, chord = t / dt * (1 - std::exp(-a * dt)) / a;
        curvature = std::max(curvature, std::abs(x - chord));
    }
    const double lo = G.inf().data()[0], hi = G.sup().data()[0];
    check(lo <= 0.0 && hi >= 0.0, b + ": G contains zero");
    check(hi >= curvature - 1e-12 || -lo >= curvature - 1e-12,
          b + ": G does not reach the curvature " + std::to_string(curvature));
}

void shrinks_with_the_time_step(const std::string &b) {
    const matlab_reference::InputSystem &s = matlab_reference::standard_inputs();
    const LinearSys sys(Tensor::from_data(s.A, {3, 3}));
    double previous = 1e9;
    for (const double dt : {0.4, 0.2, 0.1, 0.05, 0.025}) {
        const double size = max_abs(sys.correction_matrix_input(dt, 8).half_width());
        check(size < previous, b + ": G did not shrink at dt = " + std::to_string(dt));
        // size becomes the bound that the next, smaller time step must stay below
        previous = size;
    }
}

void is_tighter_with_more_terms(const std::string &b) {
    const matlab_reference::InputSystem &s = matlab_reference::standard_inputs();
    const LinearSys sys(Tensor::from_data(s.A, {3, 3}));
    check(max_abs(sys.correction_matrix_input(0.2, 10).half_width()) <=
              max_abs(sys.correction_matrix_input(0.2, 3).half_width()),
          b + ": more Taylor terms widened G");
}

/// A step size of zero and no Taylor terms are refused; with the checks off G is the same.
void checks_and_their_switch() {
    const LinearSys sys = LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}));
    check(test::raises([&] { sys.correction_matrix_input(0.0, 4); }, Error::wrong_value),
          "correction_matrix_input: time_step 0");
    check(test::raises([&] { sys.correction_matrix_input(0.1, 0); }, Error::wrong_value),
          "correction_matrix_input: taylor_terms 0");
    const Tensor on = sys.correction_matrix_input(0.1, 4).sup();
    ChecksScope off(false);
    check(test::close(sys.correction_matrix_input(0.1, 4).sup(), on, 0),
          "correction_matrix_input: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        is_zero_for_a_zero_system(b);
        encloses_the_curvature_of_a_scalar_system(b);
        shrinks_with_the_time_step(b);
        is_tighter_with_more_terms(b);
    });
    checks_and_their_switch();
    return test::finish("linear_sys correction_matrix_input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
