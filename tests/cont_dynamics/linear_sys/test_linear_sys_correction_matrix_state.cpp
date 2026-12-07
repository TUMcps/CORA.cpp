// test_linear_sys_correction_matrix_state - the correction matrix F(A, Δt, η) of linear_sys against
//
// MATLAB CORA's `taylorMatrices`, and the properties it has whatever the numbers.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/taylorMatrices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/matlab_reference.h"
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
using matlab_reference::System;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

LinearSys system_of(const System &s) { return LinearSys(Tensor::from_data(s.A, {s.n, s.n})); }

double max_abs(const Tensor &t) {
    double m = 0.0;
    for (const double v : t.data()) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

void matches_matlab_cora(const std::string &b) {
    for (const System *s : {&matlab_reference::oscillator(), &matlab_reference::three_dimensional(),
                            &matlab_reference::scalar()}) {
        const Interval F = system_of(*s).correction_matrix_state(s->time_step, s->taylor_terms);
        const std::string what = b + ": n=" + std::to_string(s->n);
        check(F.inf().shape() == std::vector<int64_t>({s->n, s->n}), what + ": shape");
        check(close(F.inf(), s->F_inf, 1e-13), what + ": the lower bounds differ from MATLAB CORA");
        check(close(F.sup(), s->F_sup, 1e-13), what + ": the upper bounds differ from MATLAB CORA");
    }
}

void is_zero_for_a_zero_system(const std::string &b) {
    const Interval F = LinearSys(Tensor::zeros({3, 3})).correction_matrix_state(0.1, 6);
    // F of A = 0 is zero
    check(max_abs(F.center()) == 0.0 && max_abs(F.half_width()) == 0.0, b + ": F of A = 0 is zero");
}

void is_an_interval(const std::string &b) {
    const System &s = matlab_reference::three_dimensional();
    const Interval F = system_of(s).correction_matrix_state(s.time_step, s.taylor_terms);
    bool ordered = true;
    for (const double r : F.half_width().data()) {
        ordered &= r >= 0.0;
    }
    check(ordered, b + ": the radius is not negative");
}

/// The curvature of a shorter step is smaller: F vanishes with the time step.
void shrinks_with_the_time_step(const std::string &b) {
    const System &s = matlab_reference::oscillator();
    double previous = 1e9;
    for (const double dt : {0.4, 0.2, 0.1, 0.05, 0.025}) {
        const double size = max_abs(system_of(s).correction_matrix_state(dt, 8).half_width());
        check(size < previous, b + ": F did not shrink at Δt = " + std::to_string(dt));
        previous = size;
    }
}

/// The remainder of the Taylor series is smaller, and F with it, when more terms are kept.
void is_tighter_with_more_terms(const std::string &b) {
    const System &s = matlab_reference::three_dimensional();
    const LinearSys sys = system_of(s);
    check(max_abs(sys.correction_matrix_state(0.2, 10).half_width()) <=
              max_abs(sys.correction_matrix_state(0.2, 3).half_width()),
          b + ": more Taylor terms widened F");
}

/// A step size of zero and no Taylor terms are refused; with the checks off F is the same.
void checks_and_their_switch() {
    const LinearSys sys = LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}));
    check(test::raises([&] { sys.correction_matrix_state(0.0, 4); }, Error::wrong_value),
          "correction_matrix_state: time_step 0");
    check(test::raises([&] { sys.correction_matrix_state(0.1, 0); }, Error::wrong_value),
          "correction_matrix_state: taylor_terms 0");
    const Tensor on = sys.correction_matrix_state(0.1, 4).sup();
    ChecksScope off(false);
    check(test::close(sys.correction_matrix_state(0.1, 4).sup(), on, 0),
          "correction_matrix_state: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        is_zero_for_a_zero_system(b);
        is_an_interval(b);
        shrinks_with_the_time_step(b);
        is_tighter_with_more_terms(b);
    });
    checks_and_their_switch();
    return test::finish("linear_sys correction_matrix_state");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
