// test_nonlinear_sys_dt_general_output_model - general_output_model: MATLAB CORA, first order
//
// The general output matrices and the nominal outputs of the pendulum of the reference agree with
// MATLAB CORA; the outputs of a nearby run differ from the nominal ones by C dx0 + sum D du to
// second order (random perturbations, fixed seed, the error falls by four when they halve); a
// linear system written as a nonlinearSysDT has the general output model of linearSysDT; wrong
// arguments are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearSysDT/computeGO.m
// PROPERTY: contDynamics/@nonlinearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/conform_testing.h"
#include "cont_dynamics/nonlinear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_conform;

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const NonlinearSysDT sys = test::nonlinear_conform::pendulum();
    const GeneralOutputModel G = sys.general_output_model(
        5, test::vec({0.5, -0.3}), test::vec({0.3, -0.1, 0.2, 0.0, 0.4}).reshape(Shape{5, 1}));
    check(test::close(G.C, ref::D_C, 1e-12), b + ": C");
    check(test::close(G.D, ref::D_D, 1e-12), b + ": D");
    check(test::close(G.y->squeeze(0), ref::D_y, 1e-12), b + ": the nominal outputs");
}

/// The model is the first order.
void the_model_is_the_first_order(const std::string &b) {
    const NonlinearSysDT sys = test::nonlinear_conform::pendulum();
    const Tensor x0 = test::vec({0.5, -0.3});
    const Tensor u = test::vec({0.3, -0.1, 0.2, 0.0, 0.4, 0.1}).reshape(Shape{6, 1});
    const GeneralOutputModel G = sys.general_output_model(5, x0, u);
    Rng rng(6);
    std::vector<double> e(7);
    rng.normal(e.data(), e.size(), 1.0);
    // the difference of a run from x0 + h dx under u + h du against C h dx + sum D h du
    const auto error = [&](double h) {
        const Tensor dx = test::vec({e[0], e[1]}) * h;
        const Tensor du = test::vec({e[2], e[3], e[4], e[5], e[6], 0.0}).reshape(Shape{6, 1}) * h;
        std::vector<Tensor> signal;
        signal.reserve(5);
        for (int64_t k = 0; k < 5; ++k) {
            signal.push_back((u + du).slice(0, k, k + 1));
        }
        const Trajectory run = sys.simulate({.initial_state = (x0 + dx).reshape(Shape{1, 2}),
                                             .t_final = 0.4,
                                             .input_signal = signal,
                                             .with_output = true});
        const Tensor y = run.y()->reshape(Shape{5, 2}); // (5, 2)
        const Tensor lin = *G.y + G.C.matmul(dx.reshape(Shape{2, 1})).squeeze(-1).expand_dims(0) +
                           G.D.matmul(du.slice(0, 0, 5).reshape(Shape{1, 5, 1, 1}))
                               .sum(1)
                               .squeeze(-1)
                               .expand_dims(0);
        return (y.expand_dims(0) - lin).abs().max().item();
    };
    const double e1 = error(1e-3), e2 = error(5e-4);
    check(e1 < 1e-5 && e2 < e1 / 3,
          b + ": second order, " + std::to_string(e1) + " then " + std::to_string(e2));
}

/// A linear system has the linear model.
void a_linear_system_has_the_linear_model(const std::string &b) {
    const NonlinearSysDT nl(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.9 * x[0] + 0.1 * x[1] + 0.2 * u[0],
                                     -0.2 * x[0] + 0.8 * x[1]};
        },
        2, 1, 0.1);
    const LinearSysDT lin(Tensor({{0.9, 0.1}, {-0.2, 0.8}}), Tensor({{0.2}, {0.0}}), std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                          0.1);
    const GeneralOutputModel G = nl.general_output_model(4, test::vec({1, 2}), test::vec({0.5}));
    const GeneralOutputModel L = lin.general_output_model(4);
    check(test::close(G.C, L.C, 1e-14) && test::close(G.D, L.D, 1e-14), b + ": C and D");
    check(test::close(G.A, L.A, 1e-14) && test::close(G.B, L.B, 1e-14), b + ": A and B");
}

/// Wrong arguments are refused.
void wrong_arguments_are_refused(const std::string &b) {
    const NonlinearSysDT sys = test::nonlinear_conform::pendulum();
    check(test::raises([&] { sys.general_output_model(0, test::vec({0, 0}), test::vec({0})); },
                       Error::wrong_value),
          b + ": no time point");
    check(test::raises([&] { sys.general_output_model(3, test::vec({0, 0, 0}), test::vec({0})); },
                       Error::dimension_mismatch),
          b + ": the state");
    check(test::raises([&] { sys.general_output_model(3, test::vec({0, 0})); },
                       Error::dimension_mismatch),
          b + ": the input is needed");
    const Tensor on = sys.general_output_model(3, test::vec({0.1, 0}), test::vec({0})).C;
    ChecksScope off(false);
    check(test::close(sys.general_output_model(3, test::vec({0.1, 0}), test::vec({0})).C, on, 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        the_model_is_the_first_order(b);
        a_linear_system_has_the_linear_model(b);
        wrong_arguments_are_refused(b);
    });
    return test::finish("nonlinearSysDT computeGO");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
