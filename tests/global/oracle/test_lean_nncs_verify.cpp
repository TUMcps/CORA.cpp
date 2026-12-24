// test_lean_nncs_verify - NeurNetContrSys::verify against the CORALean oracle
//
// The oracle's neurNetContrSys.verify (NeurNetContrSys.verifyFloat, verify.cpp's order on one
// thread), bit for bit on lean: the violating run (its start and time), the verdict, the counts,
// the boxes of the pieces in the order they are reached, the verified leaves. The oracle's inputs
// are the initial set's box, the rule and depth of the split, the verdicts of the parts that other
// rows certify, in the order they run: whether each reach verified (the reach from a violating
// run's start, the whole set, the pieces; priv_trace_verify records them), whether each simulated
// point violates each specification (the runs of simulate_random from the same seed, the check of
// the specification on the point), and the network's sensitivity at the center of the box and of
// each piece. Falsified, verified, unknown, an unconfirmed violating run, splits by either rule.
// verify runs on the host backend (the reach needs expm, which lean lacks): the cut's arithmetic
// is one rounding per entry and the network has one output, so any IEEE backend gives the bits. The
// time of a violation is that of the step end that shows it, which the oracle's verify has not.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/neur_net_contr_sys_fixture.h"
#include "dynamics/neur_net_contr_sys/private/priv_confirmed.h"
#include "dynamics/neur_net_contr_sys/private/priv_falsify.h"
#include "dynamics/neur_net_contr_sys/private/priv_starts.h"
#include "dynamics/neur_net_contr_sys/private/priv_verify_trace.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kRuns = 10;
constexpr double kHorizon = 0.5;

/// The box of a start set, as verify takes it.
Interval aux_box(const Zonotope &Z) { return Z.interval(); }
Interval aux_box(const PolyZonotope &P) { return P.interval(); }

/// The set of simulated starts, as verify takes it.
Zonotope aux_sim_set(const Zonotope &Z) { return Z; }
Zonotope aux_sim_set(const PolyZonotope &P) { return P.zonotope(); }

/// Whether each simulated point violates each specification: per step, specification and run.
std::vector<std::vector<std::vector<bool>>> aux_violates(const Trajectory &traj,
                                                         const TimedSpecifications &specs) {
    std::vector<std::vector<std::vector<bool>>> out;
    for (int64_t k = 0; k < traj.num_steps(); ++k) {
        const Tensor x = traj.points_at(k);
        const double t = traj.t()[std::size_t(k)];
        std::vector<std::vector<bool>> step;
        for (const TimedSpecification &spec : specs) {
            std::vector<bool> runs;
            for (int64_t j = 0; j < x.shape()[0]; ++j) {
                const Zonotope point(x.slice(0, j, j + 1).squeeze(0),
                                     x.zeros_like({0, x.shape()[1]}));
                runs.push_back(priv_sampled_in_window(spec, t) && !spec.spec.check(point));
            }
            step.push_back(std::move(runs));
        }
        out.push_back(std::move(step));
    }
    return out;
}

/// The network's sensitivity at the center of a box.
Tensor aux_sensitivity(const NeurNetContrSys &sys, const Interval &box) {
    return sys.network().sensitivity((box.inf() + box.sup()) * 0.5);
}

/// verify on one thread against the oracle from its recorded parts; the verdict.
template <class Set>
Verdict aux_compare(const std::string &what, const Set &X0, const TimedSpecifications &specs,
                    int seed, VerifySplit split) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), 0.05);
    const ClosedLoopOptions options = fixture::options();
    split.max_threads = 1;
    // verify, its reaches recorded
    VerifyTrace trace;
    Rng rng{uint64_t(seed)}, again{uint64_t(seed)};
    priv_trace_verify(&trace);
    const ClosedLoopVerdict mine =
        sys.verify(X0, fixture::U(), kHorizon, options, specs, kRuns, rng, split);
    priv_trace_verify(nullptr);
    // the same runs from the starts moved into the set; the sensitivities of box and pieces
    const auto [x0, u] = priv_random_starts(sys, aux_sim_set(X0), fixture::U(), kRuns, 0.5, again);
    const std::optional<Tensor> inputs =
        u ? std::optional<Tensor>(priv_inward_starts(fixture::U(), *u)) : std::nullopt;
    const Trajectory traj = sys.simulate(priv_inward_starts(aux_sim_set(X0), x0), inputs, kHorizon,
                                         std::min(sys.dt(), options.plant.time_step));
    const Interval box = aux_box(X0);
    std::vector<Tensor> sens{aux_sensitivity(sys, box)};
    for (const Interval &piece : trace.pieces) {
        sens.push_back(aux_sensitivity(sys, piece));
    }
    const std::string rule =
        split.rule == VerifySplit::Rule::sensitivity ? "sensitivity" : "widest";
    const lean::ClosedLoopVerifyRun theirs = lean::verify_closed_loop(
        box.inf(), box.sup(), rule, split.depth, aux_violates(traj, specs), trace.verdicts, sens);
    // the verdict and the counts
    const Verdict verdict = theirs.falsified  ? Verdict::falsified
                            : theirs.verified ? Verdict::verified
                                              : Verdict::unknown;
    test::check(mine.verdict == verdict, what + ": the verdict");
    test::check(mine.pieces_reached == (theirs.falsified ? 0 : theirs.reached) &&
                    mine.pieces_verified == theirs.verified_pieces &&
                    mine.max_splits == theirs.max_splits,
                what + ": the pieces reached, verified and the most splits");
    // the violating run: its start and the time its reach shows (test_lean_nncs_falsify)
    if (theirs.falsified) {
        const int64_t j = theirs.violation[0];
        const Tensor start = traj.points_at(0).slice(0, j, j + 1).squeeze(0);
        test::check(oracle::agree(what + ": the start", *mine.violating_start, start),
                    what + ": the start");
        const std::optional<double> at = priv_confirmed(
            sys, start,
            inputs ? std::optional<Tensor>(inputs->slice(0, j, j + 1).squeeze(0)) : std::nullopt,
            kHorizon, options, specs);
        test::check(at && mine.violation_time == *at, what + ": the time");
    }
    // the pieces in order and the verified leaves
    test::check(trace.pieces.size() == theirs.pieces.size(), what + ": the number of pieces");
    for (std::size_t i = 0; i < std::min(trace.pieces.size(), theirs.pieces.size()); ++i) {
        const std::string at = what + ": piece " + std::to_string(i);
        test::check(oracle::agree(at + " lo", trace.pieces[i].inf(), theirs.pieces[i].first) &&
                        oracle::agree(at + " hi", trace.pieces[i].sup(), theirs.pieces[i].second),
                    at);
    }
    test::check(mine.verified_pieces.size() == (theirs.reached == 1 ? 0 : theirs.leaves.size()),
                what + ": the number of leaves");
    for (std::size_t i = 0; i < std::min(mine.verified_pieces.size(), theirs.leaves.size()); ++i) {
        const std::string at = what + ": leaf " + std::to_string(i);
        test::check(oracle::agree(at, mine.verified_pieces[i].inf(), theirs.leaves[i].first) &&
                        oracle::agree(at, mine.verified_pieces[i].sup(), theirs.leaves[i].second),
                    at);
    }
    return mine.verdict;
}

/// The half-space x_d <= c as a specification on the whole horizon.
TimedSpecifications aux_below(int64_t d, double c) {
    const Tensor a = d == 0 ? Tensor({{1.0, 0.0}}) : Tensor({{0.0, 1.0}});
    return {TimedSpecification{Specification::safe_set(Polytope(a, Tensor::from_data({c}, {1})))}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the reach needs expm, which the lean backend lacks: verify runs on the host backend
    const std::string host = backend().name();
    if (host == "lean") {
        oracle::skipped("verify's reach needs a backend with expm");
        return test::finish("NeurNetContrSys::verify against the oracle");
    }
    oracle::run("neurNetContrSys.verify", [&](oracle::Random &) {
        if (oracle::pass() != "lean") {
            return;
        }
        const BackendScope on_host(host);
        const PolyZonotope P0(fixture::X0());
        // falsified by a run, verified by the whole set, unknown without a split
        aux_compare("falsified", P0, aux_below(0, 1.0), 2, {});
        // the earliest violating run is not the first: its start is the one reported
        for (const int seed : {1, 3, 4, 7}) {
            aux_compare("a later run first", P0, aux_below(0, 1.44), seed, {});
        }
        aux_compare("verified", P0, aux_below(0, 10.0), 2, {});
        aux_compare("verified from a zonotope", fixture::X0(), aux_below(0, 10.0), 2, {});
        // a width in (0, 0.1) of x1 on [0.3, 0.5]: a run violates, its start's reach confirms not
        const Specification narrow = Specification::custom([](const ContSet &S) {
            const Interval b = S.interval();
            const std::vector<double> lo = b.inf().data(), hi = b.sup().data();
            return hi[0] - lo[0] > 1e-9 && hi[0] - lo[0] < 0.1;
        });
        aux_compare("unconfirmed run", P0,
                    {TimedSpecification{narrow, std::pair<double, double>{0.3, 0.5}}}, 11, {});
        // bounds of x2 that the whole set cannot show: the split by either rule, from either set
        int split_seen = 0;
        for (double c = 2.36; c > 2.2 && split_seen < 2; c -= 0.005) {
            const TimedSpecifications specs = aux_below(1, c);
            const std::string at = "x2 <= " + std::to_string(c);
            if (aux_compare(at + " whole", P0, specs, 5, {}) != Verdict::unknown) {
                continue;
            }
            ++split_seen;
            for (const VerifySplit::Rule rule :
                 {VerifySplit::Rule::sensitivity, VerifySplit::Rule::widest}) {
                const std::string r = rule == VerifySplit::Rule::widest ? " widest" : " sens";
                aux_compare(at + r + " depth 8", P0, specs, 5, {.depth = 8, .rule = rule});
                aux_compare(at + r + " depth 2", P0, specs, 5, {.depth = 2, .rule = rule});
                aux_compare(at + r + " zonotope", fixture::X0(), specs, 5,
                            {.depth = 4, .rule = rule});
            }
        }
        test::check(split_seen == 2, "two bounds that only a split can show");
    });
    return test::finish("NeurNetContrSys::verify against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
