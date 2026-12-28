// test_dynamics_simulate - Dynamics: the sizes, the base classes and simulate of every system
//
// Every system answers its name, dim, input_dim and output_dim through the base class, the discrete
// ones their sampling time, and simulate(problem) of the base gives the trajectories of the class's
// default algorithm: those of the call on the class itself, for uncertain parameters with one
// matrix of the set. A system with algebraic variables refuses.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no common simulate of its systems

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// The continuous systems: two states, one input.
NonlinearSys aux_nonlinear() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-x[0] + u[0], x[0] - 2 * x[1]};
        },
        2, 1);
}

LinearSys aux_linear() {
    return LinearSys(Tensor({{-1.0, 0.0}, {1.0, -2.0}}), Tensor({{1.0}, {0.0}}));
}

/// The ARX models of order 1 with one output and one input, at the sampling time 0.5.
LinearARX aux_linear_arx() {
    return LinearARX(Tensor::stack({Tensor({{0.5}})}, 0),
                     Tensor::stack({Tensor({{1.0}}), Tensor({{0.25}})}, 0), 0.5);
}

NonlinearARX aux_nonlinear_arx() {
    return NonlinearARX(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * y[0] + u[0] + 0.25 * u[1]};
        },
        1, 1, 1, 0.5);
}

/// What a system answers: the name, the three sizes.
void aux_sizes(const Dynamics &sys, const std::string &name, int64_t n, int64_t m, int64_t p,
               const std::string &b) {
    check(sys.name() == name, b + ": " + name + ": the name");
    check(sys.dim() == n && sys.input_dim() == m && sys.output_dim() == p,
          b + ": " + name + ": the sizes");
}

void the_systems_answer_the_same_questions(const std::string &b) {
    const LinearSys lin = aux_linear();
    const NonlinearSys non = aux_nonlinear();
    aux_sizes(lin, "LinearSys", 2, 1, 2, b);
    aux_sizes(non, "NonlinearSys", 2, 1, 2, b);
    // a differential-algebraic system, then the discrete ones
    const NonlinDASys das(
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - x[0]};
        },
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - 2 * x[0]};
        },
        1, 0, 1);
    aux_sizes(das, "NonlinDASys", 1, 0, 1, b);
    const LinearSysDT dt(Tensor({{0.5, 0.0}, {0.0, 0.5}}), Tensor({{1.0}, {0.0}}), std::nullopt,
                         std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.5);
    aux_sizes(dt, "LinearSysDT", 2, 1, 2, b);
    const LinearARX arx = aux_linear_arx();
    aux_sizes(arx, "LinearARX", 1, 1, 1, b);
    aux_sizes(aux_nonlinear_arx(), "NonlinearARX", 1, 1, 1, b);
    // the base classes: continuous or discrete time, the sampling time of the latter
    const Dynamics &as_base = lin;
    check(dynamic_cast<const ContDynamics *>(&as_base) != nullptr, b + ": LinearSys is continuous");
    check(dynamic_cast<const DiscDynamics *>(&as_base) == nullptr,
          b + ": LinearSys is not discrete");
    check(dynamic_cast<const DiscDynamics &>(static_cast<const Dynamics &>(arx)).time_step() == 0.5,
          b + ": the sampling time of the ARX model");
    // a name is the user's to set
    LinearSys named = aux_linear();
    named.set_name("plant");
    check(static_cast<const Dynamics &>(named).name() == "plant", b + ": a renamed system");
}

/// The trajectories of the base call and of the call on the class are the same.
void the_base_call_is_the_default_algorithm(const std::string &b) {
    const SimulationProblem problem{.initial_state = Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                                    .input = test::vec({0.5}),
                                    .t_final = 1.0};
    const LinearSys lin = aux_linear();
    const Trajectory L = static_cast<const Dynamics &>(lin).simulate(problem);
    const Trajectory LR = lin.simulate(problem, alg::LinearSimulate{});
    check(L.num_steps() == LR.num_steps() && L.num_steps() > 1, b + ": linear: the time points");
    check(test::close(L.points_at(L.num_steps() - 1), LR.points_at(LR.num_steps() - 1), 0),
          b + ": linear: the end points");
    const NonlinearSys non = aux_nonlinear();
    const Trajectory N = static_cast<const Dynamics &>(non).simulate(problem);
    const Trajectory NR = non.simulate(problem, alg::NonlinearSimulate{});
    check(N.num_steps() == NR.num_steps() && N.num_steps() > 1, b + ": nonlinear: the time points");
    check(test::close(N.points_at(N.num_steps() - 1), NR.points_at(NR.num_steps() - 1), 0),
          b + ": nonlinear: the end points");
}

void the_discrete_systems_read_the_problem(const std::string &b) {
    // a constant input and a signal of the same values give the same run
    const LinearARX arx = aux_linear_arx();
    const Tensor y0({{0.5}});
    const Dynamics &base = arx;
    const Trajectory direct = arx.simulate(y0, 1.0, test::vec({0.5}));
    const Trajectory held =
        base.simulate({.initial_state = y0, .input = test::vec({0.5}), .t_final = 1.0});
    const std::vector<Tensor> signal(3, test::vec({0.5}));
    const Trajectory stepped =
        base.simulate({.initial_state = y0, .t_final = 1.0, .input_signal = signal});
    check(test::close(*held.y(), *direct.y(), 0), b + ": ARX: a constant input");
    check(test::close(*stepped.y(), *direct.y(), 0), b + ": ARX: a signal");
    // the nonlinear system keeps its own simulate, and the base reaches it
    const NonlinearSysDT dt(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * x[0] + u[0]};
        },
        1, 1, 0.5);
    const SimulationProblem problem{
        .initial_state = Tensor({{1.0}}), .input = test::vec({1.0}), .t_final = 1.0};
    check(test::close(static_cast<const Dynamics &>(dt).simulate(problem).points_at(2),
                      dt.simulate(problem).points_at(2), 0),
          b + ": NonlinearSysDT");
}

/// The same trajectory with the checks off.
void the_same_with_the_checks_off(const std::string &b) {
    const LinearSys lin = aux_linear();
    const SimulationProblem problem{.initial_state = Tensor({{1.0, 0.0}}), .t_final = 1.0};
    // the checks change nothing for a valid problem
    const Dynamics &base = lin;
    const Tensor on = base.simulate(problem).points_at(1);
    // with them off, the same points
    ChecksScope off(false);
    check(test::close(base.simulate(problem).points_at(1), on, 0),
          b + ": the same with the checks off");
    ChecksScope on_again(true);
    // an input and a signal together are refused
    const SimulationProblem both{.initial_state = Tensor({{1.0, 0.0}}),
                                 .input = test::vec({1.0}),
                                 .t_final = 1.0,
                                 .input_signal = std::vector<Tensor>{test::vec({1.0})}};
    check(test::raises([&] { return base.simulate(both); }, Error::wrong_value),
          b + ": input and input_signal");
}

void the_systems_without_a_trajectory_refuse(const std::string &b) {
    // a differential-algebraic system and one of uncertain parameters
    const SimulationProblem problem{.initial_state = Tensor({{1.0}}), .t_final = 1.0};
    const NonlinDASys das(
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - x[0]};
        },
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - 2 * x[0]};
        },
        1, 0, 1);
    check(test::raises([&] { return das.simulate(problem); }, Error::not_supported),
          b + ": a differential-algebraic system needs a guess of y");
    const sets::Zonotope A =
        sets::Zonotope::matrix(Tensor({{-1.0}}), Tensor({{0.1}}).expand_dims(0));
    const LinParamSys param(A);
    const double end = param.simulate(problem).x()->min().item();
    check(end >= std::exp(-1.1) - 1e-9 && end <= std::exp(-0.9) + 1e-9,
          b + ": a system of uncertain parameters runs with one matrix of its set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_systems_answer_the_same_questions(b);
        the_base_call_is_the_default_algorithm(b);
        the_discrete_systems_read_the_problem(b);
        the_same_with_the_checks_off(b);
        the_systems_without_a_trajectory_refuse(b);
    });
    return test::finish("dynamics simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
