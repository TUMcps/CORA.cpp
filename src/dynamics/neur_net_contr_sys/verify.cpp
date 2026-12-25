// verify - the verdict whether a neural network controlled system satisfies specifications
//
// First random runs are simulated; if one violates a specification, the reach from its start point
// confirms it: falsified if that reach does not explode and does not verify the specifications.
// Else (and if no run violates) the reach from the whole initial set stops at the first violating
// step; verified if it completes and the specifications hold at the exact times of its steps,
// without a tolerance. Else the initial set is split recursively: the box is cut in the middle of
// the dimension of the largest radius times mean absolute sensitivity of the network at the center
// (split.rule, split_dimension), and every piece is reached on its own, on a pool of threads:
// verified when every leaf verifies, unknown when a piece fails after depth - 1 splits. Only the
// verdict verified carries a guarantee, not the falsification (priv_falsify).
//
// Raises Error::wrong_value if num_samples < 1; the errors of reach otherwise.
//
// Syntax:
//           v = sys.verify(X0_poly, U, t_final, options, specs, num_samples, rng);
//           v = sys.verify(X0_poly, U, t_final, options, specs, num_samples, rng, split);
//           v = sys.verify(X0_poly, U, t_final, options, specs, num_samples, split);
//           v = sys.verify(X0_poly, U, t_final, options, spec, num_samples, rng, split);
//           v = sys.verify(X0_poly, U, t_final, options, spec, num_samples, split);
//           v = sys.verify(X0, U, t_final, options, specs, num_samples, rng, split);
//           v = sys.verify(X0, U, t_final, options, specs, num_samples, split);
//           v = sys.verify(X0, U, t_final, options, spec, num_samples, rng, split);
//           v = sys.verify(X0, U, t_final, options, spec, num_samples, split);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network, with e external inputs
//           X0_poly - the initial set, a polynomial zonotope of dimension n
//           X0 - the initial set, a zonotope of dimension n
//           U - the set of the external inputs, a zonotope of dimension e; none exactly if e is 0
//           t_final - the time horizon, positive and finite
//           options - the plant's algorithm and the network's options, as for reach
//           specs - a list of specifications, each on its own time window, all of which must hold
//           spec - one such specification
//           num_samples - the number of random runs that are simulated first, at least 1
//           rng - the random number generator of the simulated runs, optional (default: a fresh
//             Rng(kSeed), the same runs at each call)
//           split - how a failing set is split (optional): depth is the number of levels (default
//             0: none), max_threads the number of threads (default 8), rule the dimension of a cut:
//               sensitivity (default)   the largest radius times network sensitivity
//               widest                  the largest radius relative to the initial set's
//
// Outputs:
//           v - the verdict (verified, falsified or unknown), the start and the time of a violating
//             run, the number of runs, the pieces reached and verified (and the boxes of the
//             verified leaves), and how the whole-set reach ended
//
// See also: reach, simulate_random, split_pieces

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/progress.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_confirmed.h"
#include "dynamics/neur_net_contr_sys/private/priv_falsify.h"
#include "dynamics/neur_net_contr_sys/private/priv_halves.h"
#include "dynamics/neur_net_contr_sys/private/priv_starts.h"
#include "dynamics/neur_net_contr_sys/private/priv_verified.h"
#include "dynamics/neur_net_contr_sys/private/priv_verify_trace.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tests' record (priv_trace_verify), nullptr in production.
VerifyTrace *g_verify_trace = nullptr;


// The sets of a run -------------------------------------------------------------------------------

/// The box of a set, and the set of a box of the same kind.
Interval aux_box(const Zonotope &Z) { return Z.interval(); }
Interval aux_box(const PolyZonotope &P) { return P.interval(); }

Zonotope aux_set(const Zonotope &, const Interval &box) { return priv_piece_zonotope(box); }
PolyZonotope aux_set(const PolyZonotope &, const Interval &box) {
    return PolyZonotope(priv_piece_zonotope(box));
}


// The splitting ----------------------------------------------------------------------------------

/// The dimension in which a piece is cut: by sensitivity, or the one whose radius is largest
/// relative to the initial set's.
template <class S>
int64_t aux_cut(const NeurNetContrSys &sys, const S &X0, const Interval &box,
                const VerifySplit &split) {
    if (split.rule == VerifySplit::Rule::sensitivity) {
        return sys.split_dimension(box);
    }
    const std::vector<double> rad = box.half_width().data(), rad0 = aux_box(X0).half_width().data();
    int64_t best = 0;
    double best_ratio = -1;
    for (std::size_t i = 0; i < rad.size(); ++i) {
        const double ratio = rad0[i] > 0 ? rad[i] / rad0[i] : 0.0;
        if (ratio > best_ratio) {
            best_ratio = ratio, best = int64_t(i);
        }
    }
    return best;
}

/// A queue of pieces, taken by a pool of threads; a piece can add its two halves.
struct Tree {
    struct Piece {
        Interval box;
        int splits;
    };
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<Piece> queue;
    std::size_t running = 0;
    bool stop = false;
    std::exception_ptr failure = nullptr;
    int reached = 0, verified = 0, max_splits = 0;
    std::vector<Interval> leaves; ///< the boxes of the leaves that verified
    bool failed_at_depth = false;
};

/// The pieces of the tree: reached on `threads` threads, each failing piece split until depth - 1.
template <class S>
void aux_run_tree(const NeurNetContrSys &sys, const S &X0, const std::optional<Zonotope> &U,
                  double t_final, const ClosedLoopOptions &options,
                  const TimedSpecifications &specs, const VerifySplit &split, Tree &tree) {
    // the pieces reached, counted by every thread; the reach of a piece shows under them
    Progress pieces(std::nullopt, "pieces");
    // the workers check the linear programs as this thread does (its scopes are its own)
    const std::string check = linprog_checked() ? "on" : "off";
    const auto work = [&] {
        const LinProgCheckScope checked(check);
        for (;;) {
            Tree::Piece piece{aux_box(X0), 0};
            {
                std::unique_lock lock(tree.mutex);
                tree.wake.wait(
                    lock, [&] { return tree.stop || !tree.queue.empty() || tree.running == 0; });
                if (tree.stop || (tree.queue.empty() && tree.running == 0)) {
                    return;
                }
                // the deepest piece first, as the tree is searched depth first
                piece = tree.queue.back();
                tree.queue.pop_back();
                ++tree.running;
                if (g_verify_trace) {
                    g_verify_trace->pieces.push_back(piece.box);
                }
            }
            try {
                const ReachSet<S> R = sys.reach(aux_set(X0, piece.box), U, t_final, options, specs);
                const bool ok = priv_verified(sys, specs, R, options, t_final);
                pieces.step();
                std::unique_lock lock(tree.mutex);
                --tree.running;
                ++tree.reached;
                tree.max_splits = std::max(tree.max_splits, piece.splits);
                if (ok) {
                    ++tree.verified;
                    tree.leaves.push_back(piece.box);
                } else if (piece.splits >= split.depth - 1) {
                    // no split left: the verdict is UNKNOWN, the others need not finish
                    tree.failed_at_depth = true;
                    tree.stop = true;
                } else {
                    const int64_t d = aux_cut(sys, X0, piece.box, split);
                    if (g_verify_trace) {
                        g_verify_trace->cuts.push_back(d);
                    }
                    const auto [lo, hi] = priv_halves(piece.box, d);
                    tree.queue.push_back({hi, piece.splits + 1});
                    tree.queue.push_back({lo, piece.splits + 1});
                }
                tree.wake.notify_all();
            } catch (...) {
                std::unique_lock lock(tree.mutex);
                --tree.running;
                if (!tree.failure) {
                    tree.failure = std::current_exception();
                }
                tree.stop = true;
                tree.wake.notify_all();
            }
        }
    };
    // CORA does not reach the whole set again at level 1: it is split at once
    const int64_t d = aux_cut(sys, X0, aux_box(X0), split);
    if (g_verify_trace) {
        g_verify_trace->cuts.push_back(d);
    }
    const auto [lo, hi] = priv_halves(aux_box(X0), d);
    tree.queue = {{hi, 1}, {lo, 1}};
    // a backend without threads (Backend::allows_threads) is worked in the calling thread
    const bool several = aux_box(X0).inf().allows_threads() && backend().allows_threads();
    const int threads = several ? std::max(1, split.max_threads) : 1;
    if (threads == 1) {
        work();
    } else {
        // the pieces are the parallelism: the pools inside an operation stay at one thread
        const int previous = max_threads();
        set_num_threads(1);
        std::vector<std::thread> pool;
        pool.reserve(std::size_t(threads));
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back(work);
        }
        for (std::thread &th : pool) {
            th.join();
        }
        set_num_threads(previous);
    }
    if (tree.failure) {
        std::rethrow_exception(tree.failure);
    }
}


// The verdict -------------------------------------------------------------------------------------

/// What the witness is taken from: the sampled runs and their inputs.
struct Runs {
    const Trajectory &traj;
    const std::optional<Tensor> &inputs;
    const Zonotope &sim_set;
    bool sampled_is_set;
};

/// The row of run j.
Tensor aux_row(const Tensor &x, int64_t j) { return x.slice(0, j, j + 1).squeeze(0); }

/// The falsified verdict of run j: violated at time t, its state that of sample k.
void aux_falsified(const Runs &runs, int64_t j, std::size_t k, double t, ClosedLoopVerdict &out) {
    out.violation_time = t;
    out.violating_state = aux_row(runs.traj.points_at(int64_t(k)), j);
    out.violating_start = aux_row(runs.traj.points_at(0), j);
    out.verdict = Verdict::falsified;
}

/// The first run that violates a covered specification, if the proven reach from its start shows
/// it: the time is that of the step end, the state the run's sample nearest it.
void aux_proven_witness(const NeurNetContrSys &sys, const Runs &runs,
                        const std::optional<Zonotope> &U, double t_final,
                        const ClosedLoopOptions &options, const TimedSpecifications &specs,
                        ClosedLoopVerdict &out) {
    const int64_t j = specs.empty() ? -1 : priv_violating_run(specs, runs.traj).first;
    if (j < 0) {
        return;
    }
    const Tensor start = aux_row(runs.traj.points_at(0), j);
    const std::optional<Tensor> input =
        runs.inputs ? std::optional<Tensor>(aux_row(*runs.inputs, j)) : std::nullopt;
    // only a point that is certainly in the initial set, with an input of U, is a witness
    if (!(runs.sampled_is_set && priv_in_initial_set(runs.sim_set, start) &&
          (!input || priv_in_initial_set(*U, *input)))) {
        return;
    }
    if (const std::optional<double> at =
            priv_confirmed(sys, start, input, t_final, options, specs)) {
        const std::vector<double> &t = runs.traj.t();
        const auto nearest = std::min_element(t.begin(), t.end(), [&](double a, double b) {
            return std::abs(a - *at) < std::abs(b - *at);
        });
        aux_falsified(runs, j, std::size_t(nearest - t.begin()), *at, out);
    }
}

/// The same for the specifications that the proven reach does not cover: the reach from the start
/// does not verify them; the time is that of the sample.
void aux_unverified_witness(const NeurNetContrSys &sys, const Runs &runs,
                            const std::optional<Zonotope> &U, double t_final,
                            const ClosedLoopOptions &options, const TimedSpecifications &specs,
                            ClosedLoopVerdict &out) {
    if (specs.empty()) {
        return;
    }
    const auto [j, k] = priv_violating_run(specs, runs.traj);
    if (j >= 0) {
        const Tensor start = aux_row(runs.traj.points_at(0), j);
        if (runs.sampled_is_set && priv_in_initial_set(runs.sim_set, start) &&
            priv_unverified(sys, start, U, t_final, options, specs)) {
            aux_falsified(runs, j, k, runs.traj.t()[k], out);
        }
    }
}

template <class S>
ClosedLoopVerdict aux_verify(const NeurNetContrSys &sys, const S &X0, const Zonotope &sim_set,
                             bool sampled_is_set, const std::optional<Zonotope> &U, double t_final,
                             const ClosedLoopOptions &options, const TimedSpecifications &specs,
                             int64_t num_samples, Rng &rng, const VerifySplit &split) {
    ClosedLoopVerdict out;
    out.simulations = static_cast<int>(num_samples);
    // random runs, sampled at the steps of the reach, their starts moved into the initial set
    const double time_step = std::min(sys.dt(), options.plant.time_step);
    const auto [x0, u] = priv_random_starts(sys, sim_set, U, num_samples, 0.5, rng);
    const std::optional<Tensor> inputs =
        u ? std::optional<Tensor>(priv_inward_starts(*U, *u)) : std::nullopt;
    const Trajectory traj =
        sys.simulate(priv_inward_starts(sim_set, x0), inputs, t_final, time_step);
    // a run that violates: the covered specifications by the proven reach, then the others
    TimedSpecifications covered, others;
    for (const TimedSpecification &spec : specs) {
        (priv_covered(spec) ? covered : others).push_back(spec);
    }
    const Runs runs{traj, inputs, sim_set, sampled_is_set};
    aux_proven_witness(sys, runs, U, t_final, options, covered, out);
    if (out.verdict != Verdict::falsified) {
        aux_unverified_witness(sys, runs, U, t_final, options, others, out);
    }
    if (out.verdict == Verdict::falsified) {
        return out;
    }
    // the whole initial set, stopping at a violation (also where one start point does not confirm)
    const ReachSet<S> R = sys.reach(X0, U, t_final, options, specs);
    out.pieces_reached = 1;
    out.time_reached = R.time.back();
    out.exploded = R.exploded;
    out.violated = R.violated;
    if (priv_verified(sys, specs, R, options, t_final)) {
        out.verdict = Verdict::verified;
        out.pieces_verified = 1;
        return out;
    }
    // split recursively
    if (split.depth > 1) {
        Tree tree;
        aux_run_tree(sys, X0, U, t_final, options, specs, split, tree);
        out.pieces_reached += tree.reached;
        out.pieces_verified = tree.verified;
        out.verified_pieces = std::move(tree.leaves);
        out.max_splits = tree.max_splits;
        out.verdict = tree.stop ? Verdict::unknown : Verdict::verified;
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeurNetContrSys::verify are wrong.
void aux_check_inputs(int64_t num_samples) {
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("needs at least one simulated run"));
    }
}

/// Raises if the inputs of NeurNetContrSys::verify are wrong.
void aux_check_verify_points(int64_t num_samples) {
    // the same for a zonotope, which is its own set of start points
    if (!(num_samples >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("needs at least one simulated run"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The record --------------------------------------------------------------------------------------

void priv_record_verdict(bool ok) {
    // check inputs
    InputChecks checks;

    // 1. the tests' record, if one is set
    if (g_verify_trace) {
        g_verify_trace->verdicts.push_back(ok);
    }
}


// The tests' hook ---------------------------------------------------------------------------------

void priv_trace_verify(VerifyTrace *trace) {
    // check inputs
    InputChecks checks;

    // 1. the record of the reaches from here on
    g_verify_trace = trace;
}


// The verdicts ------------------------------------------------------------------------------------

ClosedLoopVerdict NeurNetContrSys::verify(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecifications &specs, int64_t num_samples,
                                          Rng &rng, const VerifySplit &split) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(num_samples);
    }

    // 1. the verdict of the random runs and the splitting
    return aux_verify(*this, X0, X0.zonotope(), priv_is_its_zonotope(X0), U, t_final, options,
                      specs, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecifications &specs, int64_t num_samples,
                                          Rng &rng, const VerifySplit &split) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_verify_points(num_samples);
    }

    // 1. the verdict of the random runs and the splitting
    return aux_verify(*this, X0, X0, true, U, t_final, options, specs, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecification &spec, int64_t num_samples,
                                          Rng &rng, const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. one specification is a list of one
    return verify(X0, U, t_final, options, TimedSpecifications{spec}, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecification &spec, int64_t num_samples,
                                          Rng &rng, const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. one specification is a list of one
    return verify(X0, U, t_final, options, TimedSpecifications{spec}, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecifications &specs, int64_t num_samples,
                                          const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. the runs of a fresh generator Rng(kSeed): the same at each call
    Rng rng(kSeed);
    return verify(X0, U, t_final, options, specs, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecification &spec, int64_t num_samples,
                                          const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. the runs of a fresh generator Rng(kSeed): the same at each call
    Rng rng(kSeed);
    return verify(X0, U, t_final, options, spec, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecifications &specs, int64_t num_samples,
                                          const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. the runs of a fresh generator Rng(kSeed): the same at each call
    Rng rng(kSeed);
    return verify(X0, U, t_final, options, specs, num_samples, rng, split);
}

ClosedLoopVerdict NeurNetContrSys::verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                          double t_final, const ClosedLoopOptions &options,
                                          const TimedSpecification &spec, int64_t num_samples,
                                          const VerifySplit &split) const {
    // check inputs
    InputChecks checks;

    // 1. the runs of a fresh generator Rng(kSeed): the same at each call
    Rng rng(kSeed);
    return verify(X0, U, t_final, options, spec, num_samples, rng, split);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
