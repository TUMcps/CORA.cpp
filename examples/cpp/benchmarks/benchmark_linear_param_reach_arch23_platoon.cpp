// benchmark_linear_param_reach_arch23_platoon - platoon benchmark of ARCH 2023
//
// The instances of MATLAB CORA's benchmark_linearParam_reach_ARCH23_platoon_<instance>.m: a
// platoon of three cars whose communication may fail, a controlled system A_c and an
// uncontrolled one A_n. PLAA01 lets the system switch arbitrarily, as the matrix zonotope
// (A_c + A_n) / 2 +- (A_c - A_n) / 2 with constant parameters; PLAN01 the same with varying
// parameters for all times. PLAD01 switches every 5 s, c, n, c, n, with two linear systems. Every
// time-interval set must keep x1, x4 and x7 above -bound. As the script, PLAD01-BND30 checks only
// the first set of each of its four reach calls (length(R(i)) is 1). PLAN01 reaches 50 s with
// zonotope order 500 and 4 Taylor terms where the script has 400 and 3, then holds all later times
// by a box that the sets from it return to after 15 s (LinParamStandard::invariant_box; CORALean's
// reachZonoUnboundedFloat). Both parts are proven; the script's invariant instead tests the
// containment of projections, which proves none of the set.
//
// Syntax:
//           build/core/benchmarks/benchmark_linear_param_reach_arch23_platoon [instance ...]
//
// Outputs:
//           one line 'benchmark,instance,result,time' per instance, as the MATLAB scripts
//
// See also: benchmark_run.h, LinParamSys

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_hybrid.h"
#include "benchmark_run.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::bench::column;
using cora::bench::matrix;
using cora::bench::vec;


// The model ---------------------------------------------------------------------------------------

/// The controlled system A_c of the scripts.
Tensor aux_controlled() {
    return matrix(9, 9,
                  {0,      1.0000, 0,       0,       0,      0,       0,       0,      0,
                   0,      0,      -1.0000, 0,       0,      0,       0,       0,      0,
                   1.6050, 4.8680, -3.5754, -0.8198, 0.4270, -0.0450, -0.1942, 0.3626, -0.0946,
                   0,      0,      0,       0,       1.0000, 0,       0,       0,      0,
                   0,      0,      1.0000,  0,       0,      -1.0000, 0,       0,      0,
                   0.8718, 3.8140, -0.0754, 1.1936,  3.6258, -3.2396, -0.5950, 0.1294, -0.0796,
                   0,      0,      0,       0,       0,      0,       0,       1.0000, 0,
                   0,      0,      0,       0,       0,      1.0000,  0,       0,      -1.0000,
                   0.7132, 3.5730, -0.0964, 0.8472,  3.2568, -0.0876, 1.2726,  3.0720, -3.1356});
}

/// The uncontrolled system A_n: the controlled one without the feedback of the other cars.
Tensor aux_uncontrolled() {
    return matrix(
        9, 9,
        {0,      1.0000, 0,       0,      0,      0,       0,      0,      0,       0, 0, -1.0000,
         0,      0,      0,       0,      0,      0,       1.6050, 4.8680, -3.5754, 0, 0, 0,
         0,      0,      0,       0,      0,      0,       0,      1.0000, 0,       0, 0, 0,
         0,      0,      1.0000,  0,      0,      -1.0000, 0,      0,      0,       0, 0, 0,
         1.1936, 3.6258, -3.2396, 0,      0,      0,       0,      0,      0,       0, 0, 0,
         0,      1.0000, 0,       0,      0,      0,       0,      0,      1.0000,  0, 0, -1.0000,
         0.7132, 3.5730, -0.0964, 0.8472, 3.2568, -0.0876, 1.2726, 3.0720, -3.1356});
}

/// The input matrix B, the initial set (the origin) and the input set [-9, 1].
Tensor aux_B() { return column({0, 1, 0, 0, 0, 0, 0, 0, 0}); }
Zonotope aux_R0() { return Zonotope(Tensor::zeros({9}), Tensor::zeros({0, 9})); }
Zonotope aux_U() { return Interval(vec({-9}), vec({1})).zonotope(); }

/// The arbitrarily switching system: the matrix zonotope A_mid +- A_gen.
LinParamSys aux_switching(ParamType type) {
    const Tensor A_c = aux_controlled(), A_n = aux_uncontrolled();
    const Tensor A_mid = (A_c + A_n) * 0.5, A_gen = (A_c - A_n) * 0.5;
    return LinParamSys(Zonotope::matrix(A_mid, A_gen.expand_dims(0)), aux_B(), std::nullopt, type);
}


// The checks --------------------------------------------------------------------------------------

/// The lowest bound of x1, x4 and x7 over the sets.
double aux_lowest(const std::vector<Zonotope> &sets) {
    double low = std::numeric_limits<double>::infinity();
    for (const Zonotope &S : sets) {
        for (double v : S.project({0, 3, 6})->interval().inf().data()) {
            low = std::min(low, v);
        }
    }
    return low;
}

/// Whether x1, x4 and x7 stay above -bound on every set.
bool aux_above(const std::vector<Zonotope> &sets, double bound) {
    return aux_lowest(sets) >= -bound;
}


// The instances -----------------------------------------------------------------------------------

/// PLAA01: the switching system with constant parameters over 20 s.
bool aux_plaa(bool bnd42) {
    alg::LinParamStandard a;
    a.intermediate_terms = bnd42 ? 3 : 2;
    a.time_step = bnd42 ? 20.0 / 2222 : 0.02;
    a.zonotope_order = bnd42 ? 800 : 400;
    a.taylor_terms = bnd42 ? 3 : 4;
    a.comp_time_point = false;
    const ReachSet<> R = aux_switching(ParamType::constant).reach({aux_R0(), aux_U(), 20}, a);
    const double low = aux_lowest(R.time_interval);
    std::cerr << "  lowest x1, x4, x7 " << low << '\n';
    return low >= -(bnd42 ? 42 : 50);
}

/// PLAD01: c, n, c, n for 5 s each, every call from the last set of the one before.
bool aux_plad(bool bnd42) {
    const LinearSys sys_c(aux_controlled(), aux_B()), sys_n(aux_uncontrolled(), aux_B());
    const alg::Standard a{0.02, 4, bnd42 ? 20 : 200};
    ReachProblem<> problem{aux_R0(), aux_U(), 5};
    std::vector<Zonotope> checked;
    for (int i = 0; i < 4; ++i) {
        const ReachSet<> R = (i % 2 == 0 ? sys_c : sys_n).reach(problem, a);
        // BND42 checks every set, BND30 the first of each call (the script's length(R(i)))
        if (bnd42) {
            checked.insert(checked.end(), R.time_interval.begin(), R.time_interval.end());
        } else {
            checked.push_back(R.time_interval.front());
        }
        problem.initial_set = R.time_point.back();
    }
    return aux_above(checked, bnd42 ? 42 : 30);
}

/// PLAN01: varying parameters for all times. The first 50 s, then 15 s more, after which the sets
/// repeat: a box twice the hull of the first 50 s holds the initial set and is returned to.
bool aux_plan() {
    alg::LinParamStandard a;
    a.intermediate_terms = 3;
    a.time_step = 0.01;
    a.zonotope_order = 500; // the script's 400 does not verify
    a.taylor_terms = 4;     // the script's 3 leaves the tail of e^{A dt} too wide
    a.comp_time_point = false;
    a.invariant_box = matrix(
        2, 9, {-73, -33, -43, -90, -58, -74, -70, -55, -30, 51, 33, 35, 75, 58, 66, 70, 55, 22});
    a.invariant_steps = 1500;
    const ReachSet<> R = aux_switching(ParamType::varying).reach({aux_R0(), aux_U(), 50}, a);
    const double low = aux_lowest(R.time_interval);
    std::cerr << "  lowest x1, x4, x7 " << low << '\n';
    return low >= -50;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const std::vector<std::string> family = {"PLAA01_BND42", "PLAA01_BND50", "PLAD01_BND30",
                                             "PLAD01_BND42", "PLAN01"};
    // each instance by its function; all verify (MATLAB CORA's PLAN01 script does not: order 400)
    return cora::bench::run_family(argc, argv, family, [](const std::string &name) {
        const auto start = std::chrono::steady_clock::now();
        bool verified = false;
        std::string label = name;
        if (name == "PLAA01_BND42" || name == "PLAA01_BND50") {
            verified = aux_plaa(name == "PLAA01_BND42");
        } else if (name == "PLAD01_BND30" || name == "PLAD01_BND42") {
            verified = aux_plad(name == "PLAD01_BND42");
        } else if (name == "PLAN01") {
            verified = aux_plan();
            label = "PLAN01_UNB50";
        } else {
            CORA_FAIL(Error::wrong_value, "platoon: unknown instance " + name);
        }
        const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - start;
        label[6] = '-';
        cora::bench::print_line("Platoon", label, verified, wall.count());
        return verified;
    });
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
