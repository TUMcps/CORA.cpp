// test_arx_simulate_forms - the forms of the first outputs and the inputs of the ARX simulation
//
// The first outputs of the runs are given as the window of one run (p q), the matrix (p, q), the
// runs (M, p, q) or the windows (M, p q); each form gives the same runs, and a shape of none is
// refused with dimension_mismatch. No inputs are zero inputs; a horizon below the order and inputs
// of a model without inputs are refused; a simulation problem is the call with its constant input.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_arx/arx_testing.h"
#include "testing.h"

#include <optional>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first outputs of the linear example (order 2, two outputs) in the four forms, for two runs.
struct Forms {
    Tensor matrix, runs, window, windows;
};

Forms aux_forms() {
    const Tensor a({{0.5, -0.2}, {0.1, 0.3}}), b({{-0.4, 0.2}, {0.6, 0.0}});
    return {a, Tensor::stack({a, b}, 0), a.reshape(Shape{4}),
            Tensor::stack({a.reshape(Shape{4}), b.reshape(Shape{4})}, 0)};
}

/// The outputs of a run, as the points of the trajectory.
Tensor aux_outputs(const Trajectory &T) { return *T.y(); }

/// Every form of the first outputs gives the runs of its matrices, with and without inputs.
template <class Model>
void forms(const Model &sys, const char *name) {
    const Forms f = aux_forms();
    const Tensor u = test::arx::linear_inputs().slice(0, 0, 10); // (10, 1)
    for (const bool with_input : {false, true}) {
        const std::optional<Tensor> in = with_input ? std::optional<Tensor>(u) : std::nullopt;
        const Tensor one = aux_outputs(sys.simulate(f.matrix, 0.9, in));
        check(test::close(one, aux_outputs(sys.simulate(f.window, 0.9, in)), 0.0),
              std::string(name) + ": the window is the matrix");
        const Tensor many = aux_outputs(sys.simulate(f.runs, 0.9, in));
        check(test::close(many, aux_outputs(sys.simulate(f.windows, 0.9, in)), 0.0),
              std::string(name) + ": the windows are the runs");
    }
    // the shape of none of the forms
    check(
        raises([&] { (void)sys.simulate(Tensor::zeros({3, 3}), 0.9); }, Error::dimension_mismatch),
        std::string(name) + ": a matrix of the wrong shape");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    forms(test::arx::linear(), "LinearARX");
    forms(test::arx::linear_as_nonlinear(), "NonlinearARX");

    // no inputs are zero inputs
    const NonlinearARX sys = test::arx::linear_as_nonlinear();
    const Forms f = aux_forms();
    check(test::close(*sys.simulate(f.matrix, 0.9).y(),
                      *sys.simulate(f.matrix, 0.9, Tensor::zeros({10, 1})).y(), 0.0),
          "no inputs are zero inputs");
    // a horizon below the order is refused
    check(raises([&] { (void)sys.simulate(f.matrix, 0.0); }, Error::wrong_value),
          "a horizon that holds one output of two");
    // a model without inputs takes none
    const NonlinearARX autonomous(
        [](const std::vector<tensor::Expr> &y, const std::vector<tensor::Expr> &) {
            return std::vector<tensor::Expr>{0.5 * y[1] + 0.2 * y[0]};
        },
        1, 0, 2, 0.1);
    check(
        raises(
            [&] { (void)autonomous.simulate(Tensor({{1.0}, {0.5}}), 0.5, Tensor::zeros({6, 1})); },
            Error::not_supported),
        "inputs of a model without inputs");
    check(autonomous.simulate(Tensor({{1.0}, {0.5}}), 0.5).num_steps() >= 0,
          "a model without inputs simulates");

    // a simulation problem is the call with its constant input
    const Tensor input = test::vec({0.3});
    const Trajectory call = sys.simulate(f.windows, 0.9, input);
    const Trajectory problem =
        sys.simulate({.initial_state = f.windows, .input = input, .t_final = 0.9});
    check(test::close(*call.y(), *problem.y(), 0.0), "a problem is the call");
    return test::finish("ARX simulate forms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
