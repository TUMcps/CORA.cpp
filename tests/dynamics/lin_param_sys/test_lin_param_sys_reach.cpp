// test_lin_param_sys_reach - LinParamSys reach, init_reach and post on a damped oscillator
//
// The property: for random matrices A of the set, random start points of R0 and random constant
// inputs u of U, the exact solution x(t) = e^{A t} x0 + int_0^t e^{A s} ds (B u + c) lies, at
// random times of every step, in the time-interval set of that step, and at the step times in
// the time-point sets. It is checked for one generator with constant parameters (CORA's
// expmOneParam), two generators (expmMixed), varying parameters (expmIndMixed), and an input set
// without the origin (the curvature of priv_inputTie).

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@linParamSys/initReach.m
// CORA: contDynamics/@linParamSys/post.m
// PROPERTY: contDynamics/@contDynamics/reach.m
// PROPERTY: contDynamics/@linParamSys/initReach.m
// PROPERTY: contDynamics/@linParamSys/post.m
// PROPERTY: coracpp/linParamSys/mapping_steps
// PROPERTY: coracpp/linParamSys/time_points
// CORA: contDynamics/@linParamSys/private/priv_inputSolution.m
// CORA: contDynamics/@linParamSys/private/priv_inputTie.m
// CORA: contDynamics/@linParamSys/private/priv_mappingMatrix.m
// CORA: contDynamics/@linParamSys/private/priv_tie.m
// PROPERTY: contDynamics/@linParamSys/private/priv_inputSolution.m
// PROPERTY: contDynamics/@linParamSys/private/priv_inputTie.m
// PROPERTY: contDynamics/@linParamSys/private/priv_mappingMatrix.m
// PROPERTY: contDynamics/@linParamSys/private/priv_tie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::column;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kDt = 0.05, kTFinal = 1.0, kTol = 1e-9;

/// The oscillator [-1 2; -2 -1] with h generators of size 0.1 on the diagonal and the corner.
Zonotope aux_set(int h) {
    Tensor G = Tensor({{0.1, 0.0}, {0.0, 0.1}}).expand_dims(0);
    if (h == 2) {
        G = Tensor::concat({G, Tensor({{0.0, 0.1}, {0.0, 0.0}}).expand_dims(0)}, 0);
    }
    return Zonotope::matrix(Tensor({{-1.0, 2.0}, {-2.0, -1.0}}), G);
}

/// The exact state at t from x0 for the matrix A and the constant input B u + c (augmented
/// exponential).
Tensor aux_exact(const Tensor &A, const Tensor &v, const Tensor &x0, double t) {
    const Tensor top = Tensor::concat({A, v}, -1);
    const Tensor M = Tensor::concat({top, Tensor::zeros({1, 3})}, -2) * t;
    const Tensor x = M.expm().matmul(Tensor::concat({x0, Tensor::ones({1, 1})}, -2));
    return x.slice(-2, 0, 2);
}

/// Whether reach of sys from R0 under U holds the exact trajectories (the stated property).
void encloses(const std::string &name, const LinParamSys &sys, const Zonotope &U) {
    const Zonotope R0(vec({1.0, 0.5}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    alg::LinParamStandard a;
    a.time_step = kDt;
    a.taylor_terms = 6;
    a.intermediate_terms = 3;
    a.zonotope_order = 20;
    const ReachSet<> R = sys.reach({R0, U, kTFinal}, a);
    check(R.time_interval.size() == 20 && R.time_point.size() == 21, name + ": the steps");
    Rng rng(7);
    for (int k = 0; k < 30; ++k) {
        // a member A, a start point, an input and a time
        double b[6];
        rng.uniform(b, 6, -1.0, 1.0);
        const Tensor &G = sys.A().generators();
        Tensor A = sys.A().center();
        for (int64_t g = 0; g < G.size(0); ++g) {
            A = A + G.slice(0, g, g + 1).squeeze(0) * b[g];
        }
        const Tensor x0 = R0.center().expand_dims(-1) +
                          R0.generators().matrix_transpose().matmul(column({b[2], b[3]}));
        const double u = U.center().expand_dims(-1).item() +
                         U.generators().matrix_transpose().abs().sum().item() * b[4];
        const Tensor v = sys.B()->matmul(column({u})) + sys.c().expand_dims(-1);
        const auto step = std::size_t(k % 20);
        const double t = (double(step) + 0.5 * (b[5] + 1)) * kDt;
        check(R.time_interval[step].contains(aux_exact(A, v, x0, t).squeeze(-1), "exact", kTol),
              name + ": an exact state in its time-interval set");
        check(R.time_point[step + 1].contains(
                  aux_exact(A, v, x0, double(step + 1) * kDt).squeeze(-1), "exact", kTol),
              name + ": an exact state at a step time");
    }
}

/// Steps that do not divide the horizon cover it: x' = 1 from 0 with steps of 0.3 up to 1.
void steps_cover_the_horizon() {
    const LinParamSys sys(Zonotope::matrix(Tensor({{0.0}}), Tensor({{0.0}}).expand_dims(0)),
                          Tensor({{1.0}}));
    alg::LinParamStandard a;
    a.time_step = 0.3;
    const Zonotope R0(vec({0.0}), Tensor::zeros({0, 1})), U(vec({1.0}), Tensor::zeros({0, 1}));
    const ReachSet<> R = sys.reach({R0, U, 1.0}, a);
    check(R.time_interval.size() == 4 && R.time_interval.back().contains(vec({1.0}), "exact", kTol),
          "reach: the last step holds the state at t_final");
}

/// A stiff system of one constant parameter (the sampled brake, ||A dt|| = 1000): the proven steps
/// run in balanced states and enclose the nominal solution in the given ones.
void a_stiff_system_runs_in_balanced_states() {
    const Tensor A({{-504.0, 0.0, 1e7, 1e6},
                    {0.0018, 0.0, 0.0, 0.0},
                    {0.0, 0.0, 0.0, 0.0},
                    {0.0, 0.0, 0.0, 0.0}});
    Tensor G = Tensor::zeros({1, 4, 4});
    G = G + Tensor::eye(4)
                    .slice(0, 0, 1)
                    .matrix_transpose()
                    .matmul(Tensor::eye(4).slice(0, 0, 1))
                    .expand_dims(0) *
                3.0;
    // the first step is that of one constant parameter, its sets hold e^{A t} x0
    const LinParamSys sys(Zonotope::matrix(A, G));
    const Zonotope R0(vec({0.0, 0.0, 0.05, 0.0}), Tensor::eye(4) * 1e-8);
    alg::LinParamStandard a;
    a.time_step = 1e-4;
    a.taylor_terms = 15;
    a.zonotope_order = 2;
    a.intermediate_terms = 3;
    const Tensor zero = vec({0.0, 0.0, 0.0, 0.0});
    const LinParamStep first = sys.init_reach(R0, Zonotope(zero, Tensor::zeros({0, 4})), zero, a);
    check(first.mappings.one_param != nullptr, "stiff: the steps of one constant parameter");
    const ReachSet<> R = sys.reach({R0, std::nullopt, 3e-4}, a);
    const Tensor x0 = column({0.0, 0.0, 0.05, 0.0});
    const Tensor x1 = (A * 3e-4).expm().matmul(x0).squeeze(-1);
    check(R.time_point.back().interval().contains(x1, "exact", 1e-6),
          "stiff: the state at t_final");
}

/// Wrong problems and options are refused; with the checks off reach is the same.
void checks_and_their_switch() {
    const LinParamSys sys(aux_set(1), Tensor({{0.0}, {1.0}}));
    const Zonotope R0(vec({1.0, 0.5}), Tensor({{0.05, 0.0}}));
    alg::LinParamStandard a;
    a.time_step = kDt;
    // the problem: an initial set, a horizon of a step, inputs of B
    check(
        test::raises([&] { sys.reach({std::nullopt, std::nullopt, 1.0}, a); }, Error::wrong_value),
        "reach: the problem needs an initial set");
    check(test::raises([&] { sys.reach({R0, std::nullopt, 0.01}, a); }, Error::wrong_value),
          "reach: t_final below one step");
    check(test::raises([&] { sys.reach({R0, R0, 1.0}, a); }, Error::dimension_mismatch),
          "reach: the input set of the columns of B");
    alg::LinParamStandard bad = a;
    bad.intermediate_terms = 5;
    check(test::raises([&] { sys.reach({R0, std::nullopt, 1.0}, bad); }, Error::wrong_value),
          "reach: intermediate_terms above taylor_terms");
    // a step past every order of the one-parameter series
    alg::LinParamStandard stiff = a;
    stiff.time_step = 1e5;
    const Zonotope away(vec({0.75}), Tensor({{0.25}}));
    check(test::raises([&] { sys.reach({R0, away, 1e5}, stiff); }, Error::reach_set_explosion),
          "reach: norm(A) r above (4096 + 2) / 2");
    const Tensor on = (sys.reach({R0, std::nullopt, 0.2}, a).time_interval.back()).center();
    ChecksScope off(false);
    check(close((sys.reach({R0, std::nullopt, 0.2}, a).time_interval.back()).center(), on, 0),
          "reach: the same with the checks off");
}

/// With a box the sets hold at all times: K further sets, which hold a run beyond the horizon; a
/// box that does not hold the initial set or is not returned to, and options that do not fit, are
/// refused.
void all_times() {
    const LinParamSys sys(aux_set(2), Tensor({{0.0}, {1.0}}), std::nullopt, ParamType::varying);
    const Zonotope X0(vec({1.0, 0.0}), Tensor({{0.1, 0.0}})), U(vec({0.0}), Tensor({{0.1}}));
    alg::LinParamStandard a;
    a.time_step = kDt;
    a.invariant_box = Tensor({{-4.0, -4.0}, {4.0, 4.0}});
    a.invariant_steps = 60;
    const ReachSet<> R = sys.reach({X0, U, kTFinal}, a);
    check(R.time_interval.size() == 20 + 60, "all times: k0 + K sets");
    // a run of the center matrix, long after the horizon: in one of the last K sets
    const Tensor x = aux_exact(Tensor({{-1.0, 2.0}, {-2.0, -1.0}}), column({0.0, 0.1}),
                               column({1.0, 0.0}), 37.3 * kTFinal);
    bool found = false;
    for (std::size_t k = 20; k < R.time_interval.size(); ++k) {
        found = found || R.time_interval[k].contains(x.squeeze(-1));
    }
    check(found, "all times: a state at 37.3 t_final is in a later set");
    // the refusals: each call with one thing wrong
    const auto refused = [&](const alg::LinParamStandard &o, Error::Id id, const LinParamSys &s) {
        return test::raises([&] { s.reach({X0, U, kTFinal}, o); }, id);
    };
    alg::LinParamStandard o = a;
    o.invariant_box = Tensor({{-0.5, -0.5}, {0.5, 0.5}});
    check(refused(o, Error::wrong_value, sys), "all times: the box does not hold X0");
    o.invariant_box = Tensor({{-1.2, -0.1}, {1.2, 0.1}});
    o.invariant_steps = 1;
    check(refused(o, Error::wrong_value, sys), "all times: the sets do not return");
    o = a;
    o.invariant_steps = 0;
    check(refused(o, Error::wrong_value, sys), "all times: K >= 1");
    o.invariant_box = Tensor({{4.0, 4.0}, {-4.0, -4.0}});
    check(refused(o, Error::wrong_value, sys), "all times: bounds in order");
    o.invariant_box.reset();
    o.invariant_steps = 3;
    check(refused(o, Error::wrong_value, sys), "all times: steps without a box");
    check(refused(a, Error::not_supported, LinParamSys(aux_set(1), Tensor({{0.0}, {1.0}}))),
          "all times: constant parameters");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const Tensor B = Tensor({{0.0}, {1.0}}), c = vec({0.5, 0.0});
    const Zonotope U(vec({0.05}), Tensor({{0.25}})), away(vec({0.75}), Tensor({{0.25}}));
    // one generator, two, varying parameters, and inputs that miss the origin
    encloses("one generator", LinParamSys(aux_set(1), B, c), U);
    encloses("two generators", LinParamSys(aux_set(2), B, c), U);
    encloses("varying", LinParamSys(aux_set(2), B, c, ParamType::varying), U);
    encloses("input away from 0", LinParamSys(aux_set(1), B, c), away);
    steps_cover_the_horizon();
    a_stiff_system_runs_in_balanced_states();
    checks_and_their_switch();
    all_times();
    return test::finish("lin_param_sys reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
