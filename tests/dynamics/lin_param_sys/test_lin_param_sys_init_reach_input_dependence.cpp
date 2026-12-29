// test_lin_param_sys_init_reach_input_dependence - a step whose input shares the parameters
//
//   HAND       x' = p (x - 1) rests in x = 1 for every p; with an input that does not depend on the
//              matrix the set grows by the step size
//   STATED PROPERTY  the exact states of x' = p (x - 1) + v lie in the sets, both kinds of
//              parameters; also for inputs v that are never 0, whose set over the step holds the
//              start
//   ERROR      a constant input with another number of generators

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach_inputDependence.m
// CORA: contDynamics/@linParamSys/private/priv_dependentHomSol.m
// CORA: contDynamics/@linParamSys/private/priv_highOrderMappingMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kStep = 0.1;
const alg::LinParamStandard kAlg{
    .time_step = kStep, .taylor_terms = 6, .zonotope_order = 100, .intermediate_terms = 3};

/// x' = p (x - 1), p in [-1, 1]: the matrix set, and the constant input -p.
LinParamSys aux_system(ParamType type) {
    return LinParamSys(Zonotope::matrix(Tensor({{0.0}}), Tensor({{1.0}}).expand_dims(0)),
                       std::nullopt, std::nullopt, type);
}

const Zonotope kConstant(vec({0.0}), Tensor({{-1.0}}));
const Zonotope kNoInput(vec({0.0}), Tensor::zeros({0, 1}));

/// The state after t from x under x' = p (x - 1) + v.
double aux_exact(double p, double x, double v, double t) {
    return 1 + (x - 1) * std::exp(p * t) + v * (std::exp(p * t) - 1) / p;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the rest point stays: the curvature of the step, r^2 / 4, and the remainder are left
    const Zonotope one(vec({1.0}), Tensor::zeros({0, 1}));
    const auto [R_ti, R_tp] =
        aux_system(ParamType::constant).init_reach_input_dependence(one, kNoInput, kConstant, kAlg);
    check(R_ti.interval().ball_radius().item() < 0.003 &&
              R_tp.interval().ball_radius().item() < 1e-5 && close(R_tp.center(), {1.0}, 1e-5),
          "x = 1 is at rest for every p");
    // the same input as a set of its own: the state may move
    const auto loose = aux_system(ParamType::constant).init_reach(one, kConstant, vec({0.0}), kAlg);
    check(loose.time_point->interval().ball_radius().item() > 0.09,
          "an independent input moves it");
    // the exact states over the step and at its end
    Rng rng(4);
    const Zonotope R0(vec({2.0}), Tensor({{0.5}})), U(vec({0.0}), Tensor({{0.2}}));
    for (const ParamType type : {ParamType::constant, ParamType::varying}) {
        const auto [over, end] =
            aux_system(type).init_reach_input_dependence(R0, U, kConstant, kAlg);
        for (int k = 0; k < 40; ++k) {
            const std::vector<double> r = rng.uniform(4, -1.0, 1.0);
            const double x = 2 + 0.5 * r[1], v = 0.2 * r[2], t = kStep * 0.5 * (r[3] + 1);
            check(over.contains(vec({aux_exact(r[0], x, v, t)}), "exact", 1e-12) &&
                      end.contains(vec({aux_exact(r[0], x, v, kStep)}), "exact", 1e-12),
                  "the exact states are inside");
        }
    }
    // inputs around 3: the set over the step holds the start as well
    const Zonotope away(vec({3.0}), Tensor({{0.2}}));
    for (const ParamType type : {ParamType::constant, ParamType::varying}) {
        const auto [over, end] =
            aux_system(type).init_reach_input_dependence(R0, away, kConstant, kAlg);
        for (int k = 0; k < 40; ++k) {
            const std::vector<double> r = rng.uniform(4, -1.0, 1.0);
            const double x = 2 + 0.5 * r[1], v = 3 + 0.2 * r[2], t = kStep * 0.5 * (r[3] + 1);
            check(over.contains(vec({x}), "exact", 1e-12) &&
                      over.contains(vec({aux_exact(r[0], x, v, t)}), "exact", 1e-12) &&
                      end.contains(vec({aux_exact(r[0], x, v, kStep)}), "exact", 1e-12),
                  "inputs away from the origin: the start and the exact states are inside");
        }
    }
    const auto call = [&] {
        aux_system(ParamType::constant).init_reach_input_dependence(R0, U, kNoInput, kAlg);
    };
    check(test::raises(call, Error::dimension_mismatch), "refused: no generator per parameter");
    // the same without the checks
    ChecksScope off(false);
    check(aux_system(ParamType::constant)
                  .init_reach_input_dependence(one, kNoInput, kConstant, kAlg)
                  .second.dim() == 1,
          "valid with checks off");
    return test::finish("lin_param_sys init_reach_input_dependence");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
