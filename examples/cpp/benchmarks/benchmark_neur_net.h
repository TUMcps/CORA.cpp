// benchmark_neur_net - what the AINNCS benchmark programs share
//
// The network of a name (examples/data/benchmarks/networks/<name>.nn.json and .nn.bin, which
// matlab/benchmarks/export_network_data.m writes from the example scripts), the intervals of a
// specification and of an initial set as the sets the scripts build, the algorithm options of the
// scripts, and the names of the verdicts.
//
// Syntax:
//           const NeuralNetwork nn = cora::bench::load_network("quad");
//           const PolyZonotope X0 = cora::bench::box_poly({-1, 0}, {1, 0});
//
// See also: benchmark_data.h, benchmark_neur_net_contr_reach_unicycle.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_data.h"
#include "benchmark_run.h"
#include "cora/cora.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/tanh.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace cora::bench {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The network <name>.nn.json / .nn.bin of examples/data/benchmarks/networks.
inline nn::NeuralNetwork load_network(const std::string &name) {
    // the folder of the data, and the numbers of the binary file
    const std::string folder = std::getenv("CORACPP_BENCHMARK_DATA")
                                   ? std::getenv("CORACPP_BENCHMARK_DATA")
                                   : CORACPP_BENCHMARK_DATA;
    const Json meta = Json::parse(read_file(folder + "/networks/" + name + ".nn.json"));
    const std::string bin = read_file(folder + "/networks/" + name + ".nn.bin");
    const auto *numbers = reinterpret_cast<const double *>(bin.data());
    // a layer: W row-major and b at their offsets, and the activation by name
    std::vector<nn::AnyLayer> layers;
    for (const Json &layer : meta["layers"].items) {
        const int64_t rows = layer["out"].integer(), cols = layer["in"].integer();
        const double *W = numbers + layer["W"].integer(), *b = numbers + layer["b"].integer();
        layers.emplace_back(
            nn::Linear(Tensor::from_data(std::vector<double>(W, W + rows * cols), {rows, cols}),
                       Tensor::from_data(std::vector<double>(b, b + rows), {rows})));
        const std::string &act = layer["activation"].text;
        if (act == "relu") {
            layers.push_back(nn::ReLU());
        } else if (act == "tanh") {
            layers.push_back(nn::Tanh());
        } else if (act == "sigmoid") {
            layers.push_back(nn::Sigmoid());
        }
    }
    return nn::NeuralNetwork(layers);
}

/// The interval [lo, hi] (bounds may be infinite) as the halfspaces of a polytope.
inline sets::Polytope box_polytope(const std::vector<double> &lo, const std::vector<double> &hi) {
    // one halfspace per finite bound
    const auto n = int64_t(lo.size());
    std::vector<double> A, b;
    int64_t rows = 0;
    // the upper bound as x_i <= hi, the lower one as -x_i <= -lo
    for (int64_t i = 0; i < n; ++i) {
        for (const double sign : {1.0, -1.0}) {
            const double bound = sign > 0 ? hi[std::size_t(i)] : -lo[std::size_t(i)];
            if (std::isinf(bound)) {
                continue;
            }
            // the row of the halfspace
            for (int64_t j = 0; j < n; ++j) {
                A.push_back(j == i ? sign : 0.0);
            }
            b.push_back(bound);
            ++rows;
        }
    }
    return {Tensor::from_data(A, {rows, n}), Tensor::from_data(b, {rows})};
}

/// The zonotope of the interval (CORA's zonotope(interval(lo, hi))).
inline sets::Zonotope box_zonotope(const std::vector<double> &lo, const std::vector<double> &hi) {
    const auto n = int64_t(lo.size());
    std::vector<double> c, r;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        c.push_back((lo[i] + hi[i]) / 2);
        r.push_back((hi[i] - lo[i]) / 2);
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(r, {n, 1}).diag()};
}

/// The polynomial zonotope of the interval (CORA's polyZonotope(interval(lo, hi))).
inline sets::PolyZonotope box_poly(const std::vector<double> &lo, const std::vector<double> &hi) {
    const auto n = int64_t(lo.size());
    return sets::PolyZonotope(
        sets::Interval(Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n})));
}

/// The options of the scripts: alg lin with the step, orders and the method of the network's
/// polynomials. CORACPP_AINNCS_OPTIONS = time_step,tensor_order,taylor,zonotope,error,intermediate
/// overrides the numbers (how the tuned settings were found).
inline dynamics::ClosedLoopOptions loop_options(double time_step, int tensor_order,
                                                int taylor_terms, int zonotope_order,
                                                int error_order = 0, int intermediate_order = 0,
                                                nn::PolyMethod method = nn::PolyMethod::singh) {
    dynamics::ClosedLoopOptions o;
    if (const char *tune = std::getenv("CORACPP_AINNCS_OPTIONS")) {
        std::sscanf(tune, "%lf,%d,%d,%d,%d,%d", &time_step, &tensor_order, &taylor_terms,
                    &zonotope_order, &error_order, &intermediate_order);
    }
    // the algorithm of the plant, then the method of the network
    o.plant = {.time_step = time_step,
               .taylor_terms = taylor_terms,
               .zonotope_order = zonotope_order,
               .tensor_order = tensor_order,
               .error_order = error_order,
               .intermediate_order = intermediate_order,
               .error_bound = cora::bench::error_bound()};
    o.nn.poly_method = method;
    // CORACPP_NN_REGRESSION = extremum | bracket: the error of the regression line
    if (const char *error = std::getenv("CORACPP_NN_REGRESSION")) {
        o.nn.regression_error = std::string(error) == "bracket" ? nn::RegressionError::bracket
                                                                : nn::RegressionError::extremum;
    }
    return o;
}

inline const char *verdict_name(dynamics::Verdict v) {
    return v == dynamics::Verdict::verified    ? "VERIFIED"
           : v == dynamics::Verdict::falsified ? "FALSIFIED"
                                               : "UNKNOWN";
}

/// One instance: how to verify it, and the verdict of the ARCH-COMP 2026 report (CORA).
struct AinncsInstance {
    std::string benchmark, label;
    dynamics::Verdict expected;
    double expected_time; ///< CORA's time in the report (Table 1)
    std::function<dynamics::ClosedLoopVerdict(Rng &)> run;
    std::string tuning = ""; ///< what differs from the script (settings, input), if anything
};

/// The set of a piece of verify's split, as verify builds it: the box as a zonotope or a
/// polynomial zonotope.
inline sets::Zonotope piece_set(const sets::Zonotope &, const sets::Interval &box) {
    return {(box.inf() + box.sup()) * 0.5, box.half_width().expand_dims(-1).diag()};
}
inline sets::PolyZonotope piece_set(const sets::PolyZonotope &, const sets::Interval &box) {
    return sets::PolyZonotope(box);
}

/// The zonotope that verify simulates from: the set, or the enclosure of a polynomial zonotope.
inline sets::Zonotope enclosing_zonotope(const sets::Zonotope &Z) { return Z; }
inline sets::Zonotope enclosing_zonotope(const sets::PolyZonotope &P) { return P.zonotope(); }

/// 10 random runs from X0 as 'sim,run,t,x...', sampled at 1/20 of the plant step (a smooth plot).
template <class S>
void export_runs(std::ostream &out, const dynamics::NeurNetContrSys &sys, const S &X0,
                 const std::optional<sets::Zonotope> &U, double t_final,
                 const dynamics::ClosedLoopOptions &options) {
    Rng rng(2);
    const dynamics::Trajectory traj = sys.simulate_random(
        enclosing_zonotope(X0), U, t_final, options.plant.time_step / 20, 10, 0.5, rng);
    for (std::size_t k = 0; k < std::size_t(traj.num_steps()); ++k) {
        const Tensor x = traj.points_at(int64_t(k));
        const std::vector<double> d = x.data();
        const auto n = std::size_t(x.shape()[1]);
        for (std::size_t j = 0; j < std::size_t(x.shape()[0]); ++j) {
            out << "sim," << j << ',' << traj.t()[k];
            for (std::size_t i = 0; i < n; ++i) {
                out << ',' << d[j * n + i];
            }
            out << '\n';
        }
    }
}

/// CORACPP_BENCHMARK_SETS = file: after a verified run, every verified piece reached again, its
/// sets as 'set,piece,t0,t1,inf...,sup...' (and 'extra,...' by `extra`), then the runs
/// (export_runs); CORACPP_BENCHMARK_RUNS = file writes the runs alone.
template <class S>
void export_sets(const dynamics::NeurNetContrSys &sys, const S &X0,
                 const std::optional<sets::Zonotope> &U, double t_final,
                 const dynamics::ClosedLoopOptions &options,
                 const dynamics::TimedSpecifications &specs, const dynamics::ClosedLoopVerdict &v,
                 const std::function<std::vector<double>(const sets::Zonotope &)> &extra = {}) {
    if (const char *runs = std::getenv("CORACPP_BENCHMARK_RUNS")) {
        std::ofstream out(runs);
        out.precision(17);
        export_runs(out, sys, X0, U, t_final, options);
    }
    const char *file = std::getenv("CORACPP_BENCHMARK_SETS");
    if (!file || v.verdict != dynamics::Verdict::verified) {
        return;
    }
    std::ofstream out(file);
    out.precision(17);
    // the pieces: the verified leaves, or the whole set
    std::vector<S> pieces;
    for (const sets::Interval &box : v.verified_pieces) {
        pieces.push_back(piece_set(X0, box));
    }
    if (pieces.empty()) {
        pieces.push_back(X0);
    }
    // the interval of every set over a step of every piece, and what `extra` computes
    for (std::size_t p = 0; p < pieces.size(); ++p) {
        const dynamics::ReachSet<S> R = sys.reach(pieces[p], U, t_final, options, specs);
        for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
            const sets::Interval box = R.time_interval[k].interval();
            out << "set," << p << ',' << R.time[k] << ',' << R.time[k + 1];
            for (const double d : box.inf().data()) {
                out << ',' << d;
            }
            for (const double d : box.sup().data()) {
                out << ',' << d;
            }
            out << '\n';
            if (extra) {
                out << "extra," << p << ',' << R.time[k] << ',' << R.time[k + 1];
                for (const double d : extra(enclosing_zonotope(R.time_interval[k]))) {
                    out << ',' << d;
                }
                out << '\n';
            }
        }
    }
    // a few random runs
    export_runs(out, sys, X0, U, t_final, options);
}

/// verify of the closed loop with `points` random runs (the closure owns copies of its arguments);
/// CORACPP_BENCHMARK_VERBOSE prints the interval of every set of a reach without the specification,
/// CORACPP_BENCHMARK_SETS and _RUNS export the sets and runs (export_sets).
template <class S>
std::function<dynamics::ClosedLoopVerdict(Rng &)>
make_verify(const dynamics::NonlinearSys &plant, const std::string &net, double dt, const S &X0,
            const std::optional<sets::Zonotope> &U, double t_final,
            const dynamics::ClosedLoopOptions &options, const dynamics::TimedSpecifications &specs,
            const dynamics::VerifySplit &split = {}, int64_t points = 20) {
    return [=](Rng &rng) {
        const dynamics::NeurNetContrSys sys(plant, load_network(net), dt);
        if (cora::bench::env_flag("CORACPP_BENCHMARK_VERBOSE")) {
            const dynamics::ReachSet<S> R = sys.reach(X0, U, t_final, options);
            for (std::size_t k = 0; k < R.time_point.size(); ++k) {
                const sets::Interval box = R.time_point[k].interval();
                std::cerr << "  t = " << R.time[k] << ": inf";
                for (const double d : box.inf().data()) {
                    std::cerr << ' ' << d;
                }
                std::cerr << " sup";
                for (const double d : box.sup().data()) {
                    std::cerr << ' ' << d;
                }
                std::cerr << '\n';
            }
        }
        // CORACPP_AINNCS_SPLIT = depth,threads[,rule] overrides the splitting of verify
        dynamics::VerifySplit tuned = split;
        if (const char *env = std::getenv("CORACPP_AINNCS_SPLIT")) {
            // 0 sensitivity, 1 widest
            int rule = tuned.rule == "widest" ? 1 : 0;
            std::sscanf(env, "%d,%d,%d", &tuned.depth, &tuned.max_threads, &rule);
            tuned.rule = rule == 1 ? "widest" : "sensitivity";
        }
        // CORACPP_AINNCS_POINTS = n sets the number of random runs
        int64_t runs = points;
        if (const char *env = std::getenv("CORACPP_AINNCS_POINTS")) {
            runs = std::atoll(env);
        }
        const dynamics::ClosedLoopVerdict v =
            sys.verify(X0, U, t_final, options, specs, runs, rng, tuned);
        export_sets(sys, X0, U, t_final, options, specs, v);
        return v;
    };
}

template <class S>
std::function<dynamics::ClosedLoopVerdict(Rng &)>
make_verify(const dynamics::NonlinearSys &plant, const std::string &net, double dt, const S &X0,
            const std::optional<sets::Zonotope> &U, double t_final,
            const dynamics::ClosedLoopOptions &options, const dynamics::TimedSpecification &spec,
            const dynamics::VerifySplit &split = {}, int64_t points = 20) {
    return make_verify(plant, net, dt, X0, U, t_final, options, dynamics::TimedSpecifications{spec},
                       split, points);
}

/// Runs the instance of the name, prints the line of the scripts ('benchmark,instance,verdict,
/// time', the time of the whole run) and, on stderr, what the run and the report add. True when
/// the verdict is the expected one.
inline bool run_instance(const std::vector<AinncsInstance> &instances, const std::string &name) {
    for (const AinncsInstance &inst : instances) {
        if (inst.benchmark + "-" + inst.label != name) {
            continue;
        }
        // a seeded generator, timed with the simulations as the scripts' tTotal
        Rng rng(1);
        const auto start = std::chrono::steady_clock::now();
        const dynamics::ClosedLoopVerdict out = inst.run(rng);
        const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - start;
        // the line of the scripts, then what the run adds on stderr
        std::cout << inst.benchmark << "," << inst.label << "," << verdict_name(out.verdict) << ","
                  << wall.count() << '\n'
                  << std::flush;
        if (out.verdict == dynamics::Verdict::unknown) {
            std::cerr << "  reach up to t = " << out.time_reached
                      << (out.exploded   ? " (sets exploded)"
                          : out.violated ? " (violation)"
                                         : "")
                      << '\n';
        }
        // the splitting and the simulated run of a falsification
        if (out.pieces_reached > 1) {
            std::cerr << "  split: " << out.pieces_reached << " pieces reached, "
                      << out.pieces_verified << " leaves verified, at most " << out.max_splits
                      << " splits deep\n";
        }
        if (out.violating_start) {
            std::cerr << "  a simulated run from " << *out.violating_start
                      << " violates at t = " << out.violation_time << " in " << *out.violating_state
                      << '\n';
        }
        if (!inst.tuning.empty()) {
            std::cerr << "  differs from the script: " << inst.tuning << '\n';
        }
        std::cerr << "  " << name << ": ARCH26 report (CORA): " << verdict_name(inst.expected)
                  << ", " << inst.expected_time << " s\n";
        return out.verdict == inst.expected;
    }
    CORA_FAIL(Error::wrong_value, "ainncs: unknown instance " + name);
}

/// The main of a program: the instances named on the command line, else all of them; the exit code
/// counts the verdicts that differ from the report's.
inline int run_instances(int argc, char **argv,
                         const std::function<std::vector<AinncsInstance>()> &make) {
    std::vector<std::string> names;
    for (const AinncsInstance &inst : make()) {
        names.push_back(inst.benchmark + "-" + inst.label);
    }
    return run_family(argc, argv, names,
                      [&](const std::string &name) { return run_instance(make(), name); });
}

} // namespace cora::bench

// ---------------------------------------  END OF CODE  ---------------------------------------- //
