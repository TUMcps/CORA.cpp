// verify - the verdict whether a neural network controlled system satisfies specifications
//
// First random runs are simulated; if one violates a specification, the reach from its start point
// confirms it: falsified if that reach does not explode and does not verify the specifications.
// Else (and if no run violates) the reach from the whole initial set stops at the first violating
// step; verified if it completes and the specifications hold. Else the initial set is split
// recursively: the box is cut in the middle of the dimension of the largest radius times mean
// absolute sensitivity of the network at the center (split.rule), and every piece is reached on its
// own, on a pool of threads: verified when every leaf verifies, unknown when a piece fails after
// depth - 1 splits. split_pieces and split_dimension, also in this file, give the pieces of the
// first levels and the dimension a box is cut at.
//
// Raises Error::wrong_value if num_samples < 1; Error::dimension_mismatch if a box passed to the
// splitting is no single box of dimension n; the errors of reach otherwise.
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
// See also: reach, simulate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   22-December-2026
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
#include "dynamics/neur_net_contr_sys/private/priv_holds.h"
#include "dynamics/neur_net_contr_sys/private/priv_verify_trace.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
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

/// The first run that violates a specification at a sampled time: its index (-1 if none) and
/// the sample. A run that diverged to NaN or infinity is no witness there.
std::pair<int64_t, std::size_t> aux_violating_run(const TimedSpecifications &specs,
                                                  const Trajectory &traj) {
    for (std::size_t k = 0; k < std::size_t(traj.num_steps()); ++k) {
        const Tensor x = traj.points_at(int64_t(k));
        for (const TimedSpecification &spec : specs) {
            if (!priv_in_window(spec, traj.t()[k], traj.t()[k])) {
                continue;
            }
            for (int64_t j = 0; j < x.shape()[0]; ++j) {
                const Tensor state = x.slice(0, j, j + 1).squeeze(0);
                if (priv_all_finite(state) &&
                    !spec.spec.check(Zonotope(state, x.zeros_like({0, x.shape()[1]})))) {
                    return {j, k};
                }
            }
        }
    }
    return {-1, 0};
}


// The sets of a run -------------------------------------------------------------------------------

/// The enclosing zonotope of a set.
Zonotope aux_zonotope(const Zonotope &Z) { return Z; }
Zonotope aux_zonotope(const PolyZonotope &P) { return P.zonotope(); }

/// The box of a set, and the set of a box of the same kind.
Interval aux_box(const Zonotope &Z) { return Z.interval(); }
Interval aux_box(const PolyZonotope &P) { return P.interval(); }

Zonotope aux_set(const Zonotope &, const Interval &box) {
    const Tensor c = (box.inf() + box.sup()) * 0.5;
    return Zonotope(c, box.half_width().expand_dims(-1).diag());
}
PolyZonotope aux_set(const PolyZonotope &, const Interval &box) { return PolyZonotope(box); }

/// Whether a run of the reach completed and its sets satisfy the specifications.
template <class S>
bool aux_verified(const TimedSpecifications &specs, const ReachSet<S> &R) {
    const bool ok =
        R.completed && priv_holds_reach(specs, R, [](const S &s) { return aux_zonotope(s); });
    if (g_verify_trace) {
        g_verify_trace->verdicts.push_back(ok);
    }
    return ok;
}

/// Whether the reach from the start of a violating run, without the specification, does not verify
/// them either: only then the violation is confirmed.
bool aux_confirmed(const NeurNetContrSys &sys, const Tensor &start,
                   const std::optional<Zonotope> &U, double t_final,
                   const ClosedLoopOptions &options, const TimedSpecifications &specs) {
    const PolyZonotope point{Zonotope(start, start.zeros_like({0, sys.dim()}))};
    const ReachSet<PolyZonotope> R = sys.reach(point, U, t_final, options);
    // a reach that exploded shows nothing about the run
    return !aux_verified(specs, R) && !R.exploded;
}


// The splitting ----------------------------------------------------------------------------------

/// The two halves of the box cut at the middle of dimension n.
std::pair<Interval, Interval> aux_halves(const Interval &box, int64_t n) {
    const Tensor mid = (box.inf().slice(-1, n, n + 1) + box.sup().slice(-1, n, n + 1)) * 0.5;
    const auto cut = [&](const Tensor &bound, const Tensor &value) {
        // the bound with coordinate n replaced
        return Tensor::concat(
            {bound.slice(-1, 0, n), value, bound.slice(-1, n + 1, bound.size(-1))}, -1);
    };
    return {Interval(box.inf(), cut(box.sup(), mid)), Interval(cut(box.inf(), mid), box.sup())};
}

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
                const bool ok = aux_verified(specs, R);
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
                    const auto [lo, hi] = aux_halves(piece.box, aux_cut(sys, X0, piece.box, split));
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
    const auto [lo, hi] = aux_halves(aux_box(X0), aux_cut(sys, X0, aux_box(X0), split));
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

template <class S>
ClosedLoopVerdict aux_verify(const NeurNetContrSys &sys, const S &X0, const Zonotope &sim_set,
                             const std::optional<Zonotope> &U, double t_final,
                             const ClosedLoopOptions &options, const TimedSpecifications &specs,
                             int64_t num_samples, Rng &rng, const VerifySplit &split) {
    ClosedLoopVerdict out;
    out.simulations = static_cast<int>(num_samples);
    // random runs, sampled at the steps of the reach
    const Trajectory traj = sys.simulate_random(
        sim_set, U, t_final, std::min(sys.dt(), options.plant.time_step), num_samples, 0.5, rng);
    const auto [violating, sample] = aux_violating_run(specs, traj);
    if (violating >= 0) {
        // the reach from the start of the violating run, without the specification, confirms it
        const Tensor start = traj.points_at(0).slice(0, violating, violating + 1).squeeze(0);
        if (aux_confirmed(sys, start, U, t_final, options, specs)) {
            out.violation_time = traj.t()[sample];
            out.violating_state =
                traj.points_at(int64_t(sample)).slice(0, violating, violating + 1).squeeze(0);
            out.violating_start = start;
            out.verdict = Verdict::falsified;
            return out;
        }
    }
    // the whole initial set, stopping at a violation (also where one start point does not confirm)
    const ReachSet<S> R = sys.reach(X0, U, t_final, options, specs);
    out.pieces_reached = 1;
    out.time_reached = R.time.back();
    out.exploded = R.exploded;
    out.violated = R.violated;
    if (aux_verified(specs, R)) {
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

/// Raises if the inputs of NeurNetContrSys::split_dimension are wrong.
void aux_check_inputs(const NeurNetContrSys &self, const Interval &box) {
    // the box must be a single box of the system's dimension
    if (!(box.elem_rank() == 1 && box.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the box must be a single box of the system's dimension"));
    }
}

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

// The pieces --------------------------------------------------------------------------------------

int64_t NeurNetContrSys::split_dimension(const Interval &box) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, box);
    }

    // 1. the center of the box
    const Tensor center = (box.inf() + box.sup()) * 0.5;
    // 2. the sensitivity of the outputs there
    const Tensor S = nn_.sensitivity(center);
    // 3. the mean absolute sensitivity
    const Tensor weight = S.abs().mean(0, true).squeeze(0);
    // 4. the radius of each dimension times its weight
    const std::vector<double> score = box.half_width().multiply(weight).data();
    // 5. the dimension of the largest score
    return std::max_element(score.begin(), score.end()) - score.begin();
}

std::vector<Interval> NeurNetContrSys::split_pieces(const Interval &box, int levels) const {
    // check inputs
    InputChecks checks;

    // 1. the box as the first piece
    std::vector<Interval> pieces{box};
    // 2. every level cuts each piece in two
    for (int level = 0; level < levels; ++level) {
        std::vector<Interval> next;
        for (const Interval &piece : pieces) {
            const auto [lo, hi] = aux_halves(piece, split_dimension(piece));
            next.push_back(lo);
            next.push_back(hi);
        }
        pieces = std::move(next);
    }
    // 3. the pieces
    return pieces;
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
    return aux_verify(*this, X0, X0.zonotope(), U, t_final, options, specs, num_samples, rng,
                      split);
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
    return aux_verify(*this, X0, X0, U, t_final, options, specs, num_samples, rng, split);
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
