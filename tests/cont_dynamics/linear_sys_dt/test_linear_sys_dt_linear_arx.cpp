// test_linear_sys_dt_linear_arx - linearSysDT.linearARX: MATLAB CORA and the equivalence of runs
//
// The model of "cayley_hamilton" of CORA's test system equals MATLAB CORA's ('CH'); "observer"
// has the order of CORA's 'M' (the observability index); both models, run from the first outputs
// of a run of the system with its inputs, disturbances and noise as the input [u; w; v] (fixed
// seed), give the outputs of the system; offsets and unobservable systems are refused,
// and the checks off do not change the model.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/linearARX.m
// PROPERTY: contDynamics/@linearSysDT/linearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The system of CORA's test_linearARX_reach (E = I, F = I).
LinearSysDT aux_system() {
    const Tensor A({{0.9618, 0.0286, 0.0509, -0.0265},
                    {0.0179, 1.0257, 0.0548, 0.0836},
                    {0.0066, -0.0111, 0.9378, 0.0365},
                    {0.0990, -0.0478, 0.0811, 0.9747}});
    const Tensor B = Tensor({{-2, 0, 3}, {2, 1, 0}, {0, 0, 1}, {0, -2, 1}}) * 0.25;
    const Tensor C({{1, 1, 0, 0}, {0, -0.5, 0.5, 0}});
    const Tensor D({{0, 0, 1}, {0, 0, 0}});
    return LinearSysDT(A, B, std::nullopt, C, D, std::nullopt, Tensor::eye(4), Tensor::eye(2), 0.1);
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const LinearARX ch = aux_system().linear_arx("cayley_hamilton");
    check(test::close(ch.A_bar(), matlab_reference_arx::E_Abar, 1e-10) &&
              test::close(ch.B_bar(), matlab_reference_arx::E_Bbar, 1e-10),
          b + ": CH of CORA");
    check(aux_system().linear_arx().order() == matlab_reference_arx::E_order_M,
          b + ": the order of CORA's M");
}

/// The runs are those of the system.
void runs_are_equal(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(6);
    const int64_t M = 3, K = 12;
    const auto random = [&](int64_t n, int64_t count) {
        return Zonotope(Tensor::zeros({n}), Tensor::eye(n)).rand_point(count, rng);
    };
    const Tensor x0 = random(4, M);
    const Tensor u = random(3, M * K).reshape(Shape{M, K, 3});
    const Tensor w = random(4, M * K).reshape(Shape{M, K, 4});
    const Tensor v = random(2, M * K).reshape(Shape{M, K, 2});
    const Tensor y =
        sys.simulate(x0, double(K - 1) * 0.1, u, w.slice(1, 0, K - 1), v).y()->squeeze(1);
    // the model of the input [u; w; v] from the first p outputs of the run
    const Tensor input = Tensor::concat({u, w, v}, 2);
    for (const std::string method : {"observer", "cayley_hamilton"}) {
        const LinearARX arx = sys.linear_arx(method);
        const int64_t p = arx.order();
        const Tensor run =
            arx.simulate(y.slice(1, 0, p), double(K - 1) * 0.1, input).y()->squeeze(1);
        check(test::close(run, y, 1e-8), b + ": " + method + " runs as the system");
        check(arx.input_dim() == 9 && arx.time_step() == 0.1,
              b + ": " + method + " input [u; w; v]");
    }
}

/// Wrong systems are refused.
void wrong_systems_are_refused(const std::string &b) {
    const LinearSysDT offset(Tensor({{0.5}}), Tensor({{1.0}}), test::vec({1.0}), std::nullopt,
                             std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.1);
    check(test::raises([&] { offset.linear_arx(); }, Error::not_supported), b + ": an offset");
    const LinearSysDT hidden(Tensor({{0.5, 0}, {0, 0.4}}), std::nullopt, std::nullopt,
                             Tensor({{1.0, 0.0}}), std::nullopt, std::nullopt, std::nullopt,
                             std::nullopt, 0.1);
    check(test::raises([&] { hidden.linear_arx(); }, Error::not_supported), b + ": unobservable");
    check(test::raises([&] { aux_system().linear_arx("M"); }, Error::wrong_value),
          b + ": an unknown method");
    const Tensor on = aux_system().linear_arx().B_bar();
    ChecksScope off(false);
    check(test::close(aux_system().linear_arx().B_bar(), on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        runs_are_equal(b);
        wrong_systems_are_refused(b);
    });
    return test::finish("linearSysDT linearARX");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
