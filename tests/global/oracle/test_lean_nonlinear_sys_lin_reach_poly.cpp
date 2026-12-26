// test_lean_nonlinear_sys_lin_reach_poly - alg lin from a polynomial zonotope against the oracle
//
// The step of NonlinearSys::init_reach and post with a polynomial zonotope and alg lin at a linear
// step of CORALean's is CORALean's linReachPolyLoopFloat: the Hessian remainder over the zonotope
// of the time-interval set of a pass with the applied error in its input, accepted when the error
// is at most the applied one, the sets of one closed-form step from the polynomial zonotope, whose
// enclosure keeps the factors. Both sets, their exponents and identifiers and the error the next
// step starts from are the oracle's, bit for bit at nearest, in CORA's order of the merged columns,
// on van der Pol with a cubic start set, an autonomous pendulum, TORA, ACC and a three-state system
// with products, over one to four steps in a row; post reduces as CORA's reduce (the oracle's
// reduce flag), also past rho * n generators. At tensor order 3 the step is the same at the default
// error_bound, region. reach, the loop of fixed steps, is the oracle's reachPoly: every window and
// end set.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/linReach.m
// ORACLE: contDynamics/@nonlinearSys/initReach.m
// ORACLE: contDynamics/@nonlinearSys/post.m
// ORACLE: contSet/@polyZonotope/enclose.m
// ORACLE: coracpp/nonlinearSys/poly_steps
// ORACLE: contSet/@polyZonotope/zonotope.m
// ORACLE: contDynamics/@contDynamics/private/priv_abstrerr_poly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

// the plants: van der Pol with an input, the pendulum, TORA, ACC and a three-state system
NonlinearSys van_der_pol() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
}

// the pendulum has no input
NonlinearSys pendulum() {
    return NonlinearSys(
        [](const Vars &x, const Vars &) { return Vars{x[1], -sin(x[0]) - 0.25 * x[1]}; }, 2, 0);
}

// TORA with the force as the input
NonlinearSys tora() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], -x[0] + 0.0625 * sin(x[2]), x[3], u[0]};
        },
        4, 1);
}

// ACC: the car and its lead, the acceleration of the ego car the input
NonlinearSys acc() {
    constexpr double mu = 0x1p-13;
    return NonlinearSys(
        [=](const Vars &x, const Vars &u) {
            return Vars{x[1], x[2], -2.0 * x[2] - 4.0 - mu * pow(x[1], 2),
                        x[4], x[5], -2.0 * x[5] + 2.0 * u[0] - mu * pow(x[4], 2)};
        },
        6, 1);
}

// a three-state system with products
NonlinearSys lotka() {
    return NonlinearSys(
        [](const Vars &x, const Vars &) {
            return Vars{x[0] * (1 - x[1]), x[1] * (x[0] - 1), -x[2] + x[0] * x[1]};
        },
        3, 0);
}

/// The vector (n) of the values: a center.
Tensor vec(const std::vector<double> &v) { return Tensor::from_data(v, {int64_t(v.size())}); }

/// The matrix of the rows, (rows, cols).
Tensor mat(int64_t rows, int64_t cols, const std::vector<double> &v) {
    return Tensor::from_data(v, {rows, cols});
}

alg::Linearization aux_alg(double dt, int eta, int rho) {
    alg::Linearization alg;
    alg.time_step = dt;
    alg.taylor_terms = eta;
    alg.zonotope_order = rho;
    alg.linear_step = alg::LinearStep::closed_form;
    alg.error_bound = alg::ErrorBound::loop;
    return alg;
}

/// Steps in a row from R: init_reach, then post (rho large, so that post reduces nothing), each
/// against the oracle's step from the same set and error.
void aux_chain(const std::string &name, const NonlinearSys &sys, const PolyZonotope &R,
               const std::optional<Zonotope> &U, double dt, int eta, int steps, int rho = 100000,
               int tensor_order = 2) {
    alg::Linearization alg = aux_alg(dt, eta, rho);
    // tensor order 3 at the default error_bound, region, which is CORALean's loop all the same
    if (tensor_order == 3) {
        alg.tensor_order = 3;
        alg.error_order = 5;
        alg.intermediate_order = 20;
        alg.error_bound = alg::ErrorBound::region;
    }
    std::optional<lean::Zonotope> lean_U;
    if (U) {
        lean_U = lean::Zonotope(*U);
    }
    // both sides start from the same set and the same error
    PolyNonlinearStep mine{R, R, Tensor()};
    PolyZonotope from = R;
    std::optional<Tensor> error;
    for (int k = 0; k < steps; ++k) {
        const std::string tag = name + " step " + std::to_string(k);
        const std::optional<lean::PolyLinReachResult> theirs =
            lean::NonlinearSys(sys).lin_reach_poly(lean_U, lean::PolyZonotope(from), alg, error,
                                                   k > 0);
        test::check(theirs.has_value(), tag + ": the oracle's step");
        if (!theirs) {
            return;
        }
        mine = k == 0 ? sys.init_reach(R, U, alg) : sys.post(mine, U, alg);
        oracle::check(tag + " time interval", mine.time_interval, theirs->time_interval);
        oracle::check(tag + " time point", mine.time_point, theirs->time_point);
        oracle::check(tag + " error", mine.error, theirs->abstrerr);
        from = mine.time_point;
        error = mine.error;
    }
    // reach is the oracle's loop of the fixed steps: the same windows and end sets, one per step
    const auto run = sys.reach({.initial_set = R, .input_set = U, .t_final = dt * steps}, alg);
    const auto loop = lean::NonlinearSys(sys).reach_poly(lean_U, lean::PolyZonotope(R), alg, steps);
    test::check(loop.has_value(), name + ": the oracle's loop");
    if (!loop) {
        return;
    }
    test::check(loop->size() == std::size_t(steps) && run.time_interval.size() == loop->size() &&
                    run.time_point.size() >= loop->size(),
                name + ": the steps of reach");
    const std::size_t first = run.time_point.size() - std::min(run.time_point.size(), loop->size());
    for (std::size_t k = 0; k < std::min(loop->size(), run.time_interval.size()); ++k) {
        const std::string tag = name + " reach step " + std::to_string(k);
        oracle::check(tag + " time interval", run.time_interval[k], (*loop)[k].time_interval);
        oracle::check(tag + " time point", run.time_point[first + k], (*loop)[k].time_point);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinearSys.reachPoly", [&](oracle::Random &) {
        const double s5 = 0x1p-5, s6 = 0x1p-6, s7 = 0x1p-7;
        // van der Pol, a cubic start set with a generator on two factors
        const PolyZonotope vdp(vec({1.75, 1.25}), mat(3, 2, {s5, 0, s6, s6, 0, s5}),
                               mat(1, 2, {s7, 0}), {{1, 0}, {0, 1}, {2, 1}}, {1, 2});
        const Zonotope vdp_U(Tensor({0.0}), Tensor({{s6}}));
        aux_chain("van der Pol", van_der_pol(), vdp, vdp_U, s5, 4, 3);
        const PolyZonotope pend(vec({1.0, 0.0}), mat(2, 2, {s5, 0, 0, s6}), Tensor::zeros({0, 2}),
                                {{1, 0}, {0, 1}}, {1, 2});
        aux_chain("pendulum", pendulum(), pend, std::nullopt, s5, 4, 2);
        const PolyZonotope tor(
            vec({0.375, -0.375, -0.5, 0.5}),
            mat(4, 4, {s6, 0, 0, 0, 0, s6, 0, 0, 0, 0, s6, 0, 0, 0, 0, s6}), Tensor::zeros({0, 4}),
            {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}, {1, 2, 3, 4});
        aux_chain("TORA", tora(), tor, Zonotope(Tensor({0.0}), Tensor({{0.125}})), s5, 4, 2);
        const PolyZonotope lv(vec({0.75, 1.0, 0.5}), mat(3, 3, {s6, 0, 0, 0, s6, s7, s7, 0, s6}),
                              mat(1, 3, {s7 / 2, 0, 0}), {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
        aux_chain("Lotka", lotka(), lv, std::nullopt, s6, 5, 3);
        const PolyZonotope ac(
            vec({90, 32, 0, 10, 30, 0}),
            mat(3, 6, {0.5, 0, 0, 0.25, 0, 0, 0, 0, 0, 0, 0, 0.125, 0, 0, 0, 0, 0, 0}),
            Tensor::zeros({0, 6}), {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
        aux_chain("ACC", acc(), ac, Zonotope(Tensor({1.0}), Tensor({{0.25}})), 0x1p-4, 4, 2);
        // two Taylor terms: the least order of the closed form
        aux_chain("van der Pol, two Taylor terms", van_der_pol(), vdp, vdp_U, s5, 2, 2);
        // one generator more than rho * n: reduced
        const PolyZonotope five(vec({0.0, 0.0}), mat(3, 2, {1, 0, 0, 1, 0.5, 0.5}),
                                mat(2, 2, {0.25, 0, 0, 0.25}), {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
        const PolyZonotope reduced = priv_poly_reduce_cora(five, 2);
        test::check(reduced.num_dependent() + reduced.independent_generators().shape()[0] == 4,
                    "rho n + 1 generators are reduced to rho n");
        // the reduction past rho * n generators: post boxes the shortest, as reduceCora does
        aux_chain("van der Pol rho 3", van_der_pol(), vdp, vdp_U, s5, 4, 4, 3);
        aux_chain("Lotka rho 2", lotka(), lv, std::nullopt, s6, 5, 3, 2);
        aux_chain("TORA rho 2", tora(), tor, Zonotope(Tensor({0.0}), Tensor({{0.125}})), s5, 4, 3,
                  2);
        aux_chain("ACC rho 2", acc(), ac, Zonotope(Tensor({1.0}), Tensor({{0.25}})), 0x1p-4, 4, 3,
                  2);
        // tensor order 3 at the default error_bound
        aux_chain("van der Pol order 3", van_der_pol(), vdp, vdp_U, s5, 4, 3, 100000, 3);
        aux_chain("pendulum order 3", pendulum(), pend, std::nullopt, s5, 4, 2, 100000, 3);
        aux_chain("TORA order 3", tora(), tor, Zonotope(Tensor({0.0}), Tensor({{0.125}})), s5, 4, 3,
                  2, 3);
    });
    return test::finish("lean nonlinearSys lin reach poly");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
