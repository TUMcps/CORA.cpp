// benchmark_hybrid_reach_arch23_vanderpol - coupled van der Pol oscillators (CVDP23)
//
// MATLAB CORA's benchmark_nonlinear_reach_ARCH23_vanDerPol.m with the model of
// models/Cora/coupledVanDerPol/coupledVanDerPol_ARCH23.m, numbers copied: two van der Pol
// oscillators (x1, x2) and (x3, x4) coupled by the parameter x5, a state with x5' = 0. The
// hybrid automaton has three locations on both sides of the plane c'x = d (the dynamics are the
// same in all of them, the plane only splits the analysis); the initial set is split into 13
// intervals, each a polynomial zonotope, and the specification is x2 < 2.75 and x4 < 2.75 for all
// of them. Algorithm "poly" with tensor order 3, guards by zonoGirard and PCA; the settings differ
// from the script (aux_alg): a third of the work, the same verdict. The 13 runs are independent:
// they run on one thread each, all 13 at once, timed together; MATLAB CORA runs them in sequence.
//
// Syntax:
//           build/core/benchmarks/benchmark_hybrid_reach_arch23_vanderpol [CVDP23]
//
// Outputs:
//           one line 'benchmark,instance,result,time', as the MATLAB script
//
// See also: benchmark_hybrid.h, benchmark_hybrid_reach_arch23_spacecraft.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_hybrid.h"
#include "benchmark_run.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/specification/specification.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using namespace cora::specification;
using cora::bench::hyperplane;
using cora::bench::matrix;
using cora::bench::vec;

/// The dynamics of the model: x1' = x2, x2' = (1 - x1^2) x2 + x5 (x3 - x1) - x1, and the same
/// for (x3, x4) with the coupling reversed, x5' = 0; the input u is not used.
std::vector<Expr> aux_dynamics(const std::vector<Expr> &x, const std::vector<Expr> &) {
    const Expr coupling = x[4] * (x[2] - x[0]);
    return {x[1], (1 - pow(x[0], 2)) * x[1] + coupling - x[0], x[3],
            (1 - pow(x[2], 2)) * x[3] - coupling - x[2], Expr(0.0)};
}

/// The automaton: the plane c'x = d splits the state space, and the jumps map by the identity.
HybridAutomaton aux_automaton() {
    const std::vector<double> c = {-0.9808, -0.7286, -0.9808, -0.7286, 0};
    const double d = -0.9811;
    std::vector<double> minus_c;
    minus_c.reserve(c.size());
    for (const double v : c) {
        minus_c.push_back(-v);
    }
    const NonlinearSys sys(aux_dynamics, 5, 1);
    const LinearReset id(Tensor::eye(5), std::nullopt, Tensor::zeros({5}));
    Location loc1("loc1", Polytope(matrix(1, 5, c), vec({d})),
                  {Transition(hyperplane(c, d), id, 1)}, sys);
    Location loc2("loc2", Polytope(matrix(1, 5, minus_c), vec({-d})),
                  {Transition(hyperplane(minus_c, -d), id, 2)}, sys);
    Location loc3("loc3", Polytope(matrix(1, 5, {1, 0, 0, 0, 0}), vec({1000})), {}, sys);
    return HybridAutomaton("vanDerPol_hybrid", {loc1, loc2, loc3});
}

/// The 13 intervals of the initial set: (x1, x2) and (x3, x4) in I1 or I2, x5 in a part of [1, 3].
std::vector<Interval> aux_initial_sets() {
    const auto box = [](double lo1, double hi1, double lo2, double hi2, double x5_lo,
                        double x5_hi) {
        return Interval(vec({lo1, lo2, lo1, lo2, x5_lo}), vec({hi1, hi2, hi1, hi2, x5_hi}));
    };
    const std::vector<std::array<double, 2>> x5 = {
        {1, 1.4}, {1.4, 1.8}, {1.8, 2.1}, {2.1, 2.3}, {2.3, 2.45}, {2.45, 2.66}, {2.66, 3}};
    const std::vector<std::array<double, 2>> x5_2 = {{1, 1.4},    {1.4, 1.8},   {1.8, 2.2},
                                                     {2.2, 2.43}, {2.43, 2.66}, {2.66, 3}};
    std::vector<Interval> sets;
    sets.reserve(x5.size() + x5_2.size());
    // (x1, x2) in [1.25, 1.4] x [2.35, 2.45] for the first seven, [1.4, 1.55] x ... for the rest
    for (const auto &b : x5) {
        sets.push_back(box(1.25, 1.4, 2.35, 2.45, b[0], b[1]));
    }
    for (const auto &b : x5_2) {
        sets.push_back(box(1.4, 1.55, 2.35, 2.45, b[0], b[1]));
    }
    return sets;
}

/// The specifications: x2 < 2.75 and x4 < 2.75 (the unsafe sets -x2 <= -2.75 and -x4 <= -2.75).
std::vector<HybridSpecification> aux_specs() {
    return {
        {Specification::unsafe_set(Polytope(matrix(1, 5, {0, -1, 0, 0, 0}), vec({-2.75}))), {}},
        {Specification::unsafe_set(Polytope(matrix(1, 5, {0, 0, 0, -1, 0}), vec({-2.75}))), {}}};
}

/// The options of the script, except three that only cost time here: the time step 0.007 (the
/// script: 0.005), the error order 4 (10) and the intermediate order 10 (50); all 13 intervals
/// still verify (0.0075, error order 3 or intermediate order 5 lose one).
alg::HybridStandard aux_alg() {
    alg::HybridStandard a;
    a.time_step = {0.007};
    a.taylor_terms = 3;
    a.zonotope_order = 100;
    a.tensor_order = 3;
    a.error_order = 4;
    a.intermediate_order = 10;
    a.polynomialization = true;
    a.guard_intersect = alg::ZonoGirard{{alg::Enclose::pca}};
    return a;
}

/// Reaches one interval of the initial set; with CORACPP_BENCHMARK_VERBOSE, each branch is listed.
bool aux_reach_box(const HybridAutomaton &HA, const alg::HybridStandard &a,
                   const std::vector<HybridSpecification> &specs, const Interval &box) {
    HybridReachProblem problem;
    problem.initial_poly_set = PolyZonotope(box);
    problem.start_location = 0;
    problem.t_final = 7;
    const HybridReachSet R = HA.reach(problem, a, specs);
    if (cora::bench::env_flag("CORACPP_BENCHMARK_VERBOSE")) {
        for (const ReachSet<Set> &b : R.branches) {
            std::cerr << "    location " << b.location << ": " << b.time_interval.size()
                      << " sets from " << b.time_point_times.front()[0] << " to "
                      << b.time_point_times.back()[1] << '\n';
        }
    }
    return R.verified;
}

/// Runs the 13 intervals (independent: each on its own thread, the pools inside an operation at
/// one thread) and prints the line of the script: the verdict is all of them.
bool aux_run(const std::string &name) {
    if (name != "CVDP23") {
        CORA_FAIL(Error::wrong_value, "vanderpol: unknown instance " + name);
    }
    const HybridAutomaton HA = aux_automaton();
    const alg::HybridStandard a = aux_alg();
    const std::vector<HybridSpecification> specs = aux_specs();
    const std::vector<Interval> boxes = aux_initial_sets();
    const auto start = std::chrono::steady_clock::now();
    // the threads take the next interval until none is left (a failure is raised after the join)
    std::vector<char> verified(boxes.size(), 0);
    std::vector<double> seconds(boxes.size(), 0.0);
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex mutex;
    const auto work = [&] {
        for (std::size_t i = next++; i < boxes.size(); i = next++) {
            try {
                const auto begin = std::chrono::steady_clock::now();
                verified[i] = aux_reach_box(HA, a, specs, boxes[i]);
                const std::chrono::duration<double> took = std::chrono::steady_clock::now() - begin;
                seconds[i] = took.count();
            } catch (...) {
                const std::lock_guard lock(mutex);
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
    };
    // one thread per interval, the pools inside an operation at one thread meanwhile
    const int threads = int(std::min<std::size_t>(boxes.size(), std::size_t(max_threads())));
    const int previous = max_threads();
    if (threads > 1) {
        set_num_threads(1);
    }
    std::vector<std::thread> pool;
    pool.reserve(std::size_t(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back(work);
    }
    for (std::thread &th : pool) {
        th.join();
    }
    if (threads > 1) {
        set_num_threads(previous);
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    // the verdict: every split verified
    bool all_verified = true;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        std::cerr << "  split " << i + 1 << "/13: " << (verified[i] ? "verified" : "not verified")
                  << " in " << seconds[i] << " s\n";
        all_verified = all_verified && verified[i];
    }
    const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - start;
    cora::bench::print_line("CVDP23", "", all_verified, wall.count());
    std::cerr << "  differs from the script: time step 0.007, error order 4, intermediate order 10"
                 " (the script: 0.005, 10, 50)\n";
    return all_verified;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) { return cora::bench::run_family(argc, argv, {"CVDP23"}, aux_run); }

// ---------------------------------------  END OF CODE  ---------------------------------------- //
