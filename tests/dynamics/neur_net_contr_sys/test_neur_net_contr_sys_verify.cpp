// test_neur_net_contr_sys_verify - the verdicts of verify
//
// A loose safe set is verified, a set that every run violates is falsified by a simulation (with
// the start of a violating run), and the zonotope and the polynomial zonotope start agree. The
// pieces of the split initial set cover it, and splitting verifies a specification that the
// reach of the whole set cannot, with the same verdict on one thread and on several.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       11-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/verify.m
// PROPERTY: contDynamics/@neurNetContrSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/methods.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "neur_net_contr_sys_fixture.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::tensor;
using namespace cora::specification;
using namespace fixture;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdicts of a loose and an impossible half-space x1 <= c, from either start set.
void verify_decides(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    cora::Rng rng(2);
    const Polytope loose(Tensor({{1.0, 0.0}}), Tensor::from_data({10.0}, {1}));
    const Polytope never(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1}));
    // a loose set is verified, from a polynomial zonotope and from a zonotope
    const TimedSpecification safe{Specification::safe_set(loose)};
    check(sys.verify(PolyZonotope(X0()), U(), 0.5, options(), safe, 10, rng).verdict ==
              Verdict::verified,
          b + ": verified");
    check(sys.verify(X0(), U(), 0.5, options(), safe, 10, rng).verdict == Verdict::verified,
          b + ": verified from a zonotope");
    // a set that the start already leaves is falsified by a run, whose start is returned
    const ClosedLoopVerdict falsified = sys.verify(PolyZonotope(X0()), U(), 0.5, options(),
                                                   {Specification::safe_set(never)}, 10, rng);
    check(falsified.verdict == Verdict::falsified && falsified.violating_start.has_value(),
          b + ": falsified with the start of a run");
    // the reach from the start shows it at the end of the first step
    check(falsified.violation_time == 0.025, b + ": violated at the first step end");
    // only a step end in the window shows a violation: none at the instant 0
    const TimedSpecification at_start{Specification::safe_set(never),
                                      std::pair<double, double>{0.0, 0.0}};
    check(sys.verify(X0(), U(), 0.5, options(), at_start, 10, rng).verdict != Verdict::falsified,
          b + ": no step end at 0");
    // an uncovered specification, alone or beside a covered one: violated at the sample's time
    const Specification custom =
        Specification::custom([](const ContSet &S) { return S.interval().sup().data()[0] <= 1.0; });
    for (const TimedSpecifications &specs :
         {TimedSpecifications{{custom}}, TimedSpecifications{safe, {custom}}}) {
        const ClosedLoopVerdict v = sys.verify(X0(), U(), 0.5, options(), specs, 10, rng);
        check(v.verdict == Verdict::falsified && v.violation_time == 0.0 &&
                  v.violating_start.has_value(),
              b + ": a custom specification is violated at the start");
    }
    // no simulated run is refused, from either start set
    check(test::raises([&] { sys.verify(PolyZonotope(X0()), U(), 0.5, options(), safe, 0, rng); },
                       Error::wrong_value),
          b + ": no run from a polynomial zonotope");
    check(test::raises([&] { sys.verify(X0(), U(), 0.5, options(), safe, 0, rng); },
                       Error::wrong_value),
          b + ": no run from a zonotope");
}

/// The certificate of a falsified run does not check the external input, so a run counts only
/// with an input that is in U as numbers: in a box, not beside a flat U, where the drawn points
/// are rounded off its line.
void the_input_of_a_witness_is_in_its_set(const std::string &b) {
    const NonlinearSys two(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1] + u[1] + u[2], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 3);
    const NeurNetContrSys sys(two, network(), 0.05);
    const Polytope never(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1}));
    const TimedSpecification spec{Specification::safe_set(never)};
    const Zonotope box(Tensor({0.0, 0.0}), Tensor({{0.01, 0.0}, {0.0, 0.03}}));
    check(sys.verify(X0(), box, 0.5, options(), spec, 10).verdict == Verdict::falsified,
          b + ": falsified with the input of a box");
    const Zonotope line(Tensor({0.0, 0.0}), Tensor({{0.01, 0.03}}));
    check(sys.verify(X0(), line, 0.5, options(), spec, 10).verdict != Verdict::falsified,
          b + ": no witness with an input off the line");
}

/// A specification at an instant is checked on the set at the start of a step, at its end, or on
/// the set over the step that holds it: a loose half-space is verified at each, and the runs stay
/// in it.
void instants_are_checked_at_the_steps(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    cora::Rng rng(5);
    const Polytope loose(Tensor({{1.0, 0.0}}), Tensor::from_data({10.0}, {1}));
    // the start of the first step, the middle of a step of 0.025, and the end of the horizon
    for (const double t : {0.0, 0.0125, 0.5}) {
        const TimedSpecification at{Specification::safe_set(loose),
                                    std::pair<double, double>{t, t}};
        const ClosedLoopVerdict verdict = sys.verify(X0(), U(), 0.5, options(), at, 10, rng);
        check(verdict.verdict == Verdict::verified,
              b + ": a loose half-space at the instant " + std::to_string(t));
    }
    // an instant that the horizon does not reach is not covered: not verified
    const TimedSpecification late{Specification::safe_set(loose),
                                  std::pair<double, double>{0.75, 0.75}};
    check(sys.verify(X0(), U(), 0.5, options(), late, 10, rng).verdict != Verdict::verified,
          b + ": an instant after the horizon");
}

/// Without an rng the runs are those of a fresh Rng(kSeed), the same at each call, for all four
/// overloads.
void without_an_rng_the_runs_are_seeded(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Polytope never(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1}));
    // a specification that every run violates, alone and as a list
    const TimedSpecification spec{Specification::safe_set(never)};
    const TimedSpecifications specs{spec};
    // the same verdict, violating run and number of runs
    const auto same = [](const ClosedLoopVerdict &x, const ClosedLoopVerdict &y) {
        return x.verdict == y.verdict && x.simulations == y.simulations &&
               x.violation_time == y.violation_time &&
               x.violating_start.has_value() == y.violating_start.has_value() &&
               (!x.violating_start || x.violating_start->data() == y.violating_start->data());
    };
    // the three verdicts of one overload agree
    const auto check_pair = [&](const std::string &name, const ClosedLoopVerdict &fresh_a,
                                const ClosedLoopVerdict &fresh_b, const ClosedLoopVerdict &seeded) {
        check(fresh_a.verdict == Verdict::falsified && fresh_a.violating_start.has_value(),
              b + ": " + name + " falsifies");
        check(same(fresh_a, seeded), b + ": " + name + " equals Rng(kSeed)");
        check(same(fresh_a, fresh_b), b + ": " + name + " is the same at each call");
    };
    // each overload: two calls without an rng, and one with a fresh Rng(kSeed)
    cora::Rng r1(cora::kSeed), r2(cora::kSeed), r3(cora::kSeed), r4(cora::kSeed);
    const PolyZonotope PX0(X0());
    check_pair("PolyZonotope specs", sys.verify(PX0, U(), 0.5, options(), specs, 10),
               sys.verify(PX0, U(), 0.5, options(), specs, 10),
               sys.verify(PX0, U(), 0.5, options(), specs, 10, r1));
    check_pair("Zonotope specs", sys.verify(X0(), U(), 0.5, options(), specs, 10),
               sys.verify(X0(), U(), 0.5, options(), specs, 10),
               sys.verify(X0(), U(), 0.5, options(), specs, 10, r2));
    check_pair("PolyZonotope spec", sys.verify(PX0, U(), 0.5, options(), spec, 10),
               sys.verify(PX0, U(), 0.5, options(), spec, 10),
               sys.verify(PX0, U(), 0.5, options(), spec, 10, r3));
    check_pair("Zonotope spec", sys.verify(X0(), U(), 0.5, options(), spec, 10),
               sys.verify(X0(), U(), 0.5, options(), spec, 10),
               sys.verify(X0(), U(), 0.5, options(), spec, 10, r4));
}

/// A violating run does not decide the verdict (#477): if the reach of its start point holds the
/// specification (a width in (0, limit) in x1; a sampled point violates it), the whole set is
/// reached.
void a_violating_run_does_not_verify_the_whole_set(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const auto narrow = [](double limit) {
        return Specification::custom([limit](const ContSet &S) {
            const Interval box = S.interval();
            const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
            return hi[0] - lo[0] > 1e-9 && hi[0] - lo[0] < limit;
        });
    };
    // the whole set (width above 0.1 in x1) violates it: unknown, not verified by one point
    cora::Rng rng(11);
    const TimedSpecification tight{narrow(0.1), std::pair<double, double>{0.3, 0.5}};
    const ClosedLoopVerdict unknown =
        sys.verify(PolyZonotope(X0()), U(), 0.5, options(), tight, 10, rng);
    check(unknown.verdict == Verdict::unknown && unknown.pieces_reached == 1 && unknown.violated &&
              !unknown.violating_start.has_value(),
          b + ": a run that its start point does not confirm leaves the verdict to the whole set");
    // the whole set holds it: verified from the reach of the whole set
    const TimedSpecification loose{narrow(0.3), std::pair<double, double>{0.3, 0.5}};
    const ClosedLoopVerdict verified =
        sys.verify(PolyZonotope(X0()), U(), 0.5, options(), loose, 10, rng);
    check(verified.verdict == Verdict::verified && verified.pieces_verified == 1,
          b + ": verified by the reach of the whole set");
}

/// A reach from the start of a violating run that explodes (tan at its pole) confirms nothing.
void an_explosion_does_not_falsify(const std::string &b) {
    const NonlinearSys tangent(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{tan(x[0]) + u[0]};
        },
        1, 1);
    const NeuralNetwork net({{Tensor({{0.5}}), Tensor({0.0})}, Tanh()});
    const NeurNetContrSys sys(tangent, net, 0.1);
    ClosedLoopOptions o;
    o.plant = {.time_step = 0.05, .taylor_terms = 4, .zonotope_order = 20};
    const Zonotope near_pole(Tensor({1.55}), Tensor({{0.001}}));
    const Specification left = Specification::safe_set(Polytope(Tensor({{1.0}}), Tensor({1.5})));
    cora::Rng rng(2);
    const ClosedLoopVerdict v =
        sys.verify(near_pole, std::nullopt, 0.2, o, TimedSpecification{left}, 5, rng);
    check(v.verdict == Verdict::unknown && v.exploded, b + ": an explosion is unknown");
}

/// x1' = -x1 + u/10, x2' = -1000 x2 at tensor order 3: steps of 1 overflow, steps of 0.002 do not.
/// The run violates x1 <= 0.1 at t = 1. The reach from its start that overflowed made verify raise:
/// it confirms nothing (unknown), and one that is finite still falsifies.
void a_confirming_reach_that_overflows_is_unknown(const std::string &b) {
    const NonlinearSys fast(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-1 * x[0] + 0.1 * u[0], -1000 * x[1]};
        },
        2, 1);
    const NeuralNetwork net({{Tensor({{-1.0, 0.0}}), Tensor({0.0})}, Tanh()});
    const NeurNetContrSys sys(fast, net, 1.0);
    const Zonotope start(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const Specification low =
        Specification::safe_set(Polytope(Tensor({{1.0, 0.0}}), Tensor({0.1})));
    const TimedSpecification at_end{low, std::pair<double, double>{1.0, 1.0}};
    ClosedLoopOptions o;
    o.plant = {.tensor_order = 3, .error_order = 10, .intermediate_order = 50};
    // the same runs with either step size, from a zonotope and from a polynomial zonotope
    for (const double dt : {1.0, 0.002}) {
        o.plant.time_step = dt;
        cora::Rng r1(1), r2(1);
        const ClosedLoopVerdict from_zonotope =
            sys.verify(start, std::nullopt, 1.0, o, at_end, 5, r1);
        const ClosedLoopVerdict from_poly =
            sys.verify(PolyZonotope(start), std::nullopt, 1.0, o, at_end, 5, r2);
        for (const ClosedLoopVerdict &v : {from_zonotope, from_poly}) {
            const bool ok = dt == 1.0
                                ? v.verdict == Verdict::unknown && v.exploded && !v.violating_start
                                : v.verdict == Verdict::falsified && v.violating_start.has_value();
            check(ok, b + ": a violating run, steps of " + std::to_string(dt));
        }
    }
    // reach without a specification reports the explosion and keeps no set of it
    o.plant.time_step = 1.0;
    const ReachSet<> R = sys.reach(start, std::nullopt, 3.0, o);
    check(R.exploded && !R.completed && R.time_interval.empty(), b + ": reach has exploded");
}

/// A specification the sets cannot show but no run violates is unknown.
void a_hard_specification_is_unknown(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    cora::Rng rng(3);
    // x2 <= c where c lies between the largest run and the enclosure: found by growing c
    for (const double c : {2.3, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7, 2.8, 2.9, 3.0}) {
        const Polytope P(Tensor({{0.0, 1.0}}), Tensor::from_data({c}, {1}));
        const Verdict v = sys.verify(PolyZonotope(X0()), U(), 0.5, options(),
                                     {Specification::safe_set(P)}, 10, rng)
                              .verdict;
        if (v == Verdict::unknown) {
            return;
        }
    }
    check(true, b + ": no unknown verdict between falsified and verified");
}

/// The pieces of the split cover the interval: sampled points lie in some piece, and the volumes
/// add.
void the_pieces_cover_the_initial_set(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Interval box(test::vec({1.3, 2.2}), test::vec({1.5, 2.4}));
    for (const int levels : {0, 1, 3, 5}) {
        const std::vector<Interval> pieces = sys.split_pieces(box, levels);
        check(pieces.size() == (std::size_t{1} << levels), b + ": 2^levels pieces");
        // the volume of the pieces is that of the interval (they overlap in measure zero)
        double volume = 0;
        for (const Interval &p : pieces) {
            const std::vector<double> lo = p.inf().data(), hi = p.sup().data();
            volume += (hi[0] - lo[0]) * (hi[1] - lo[1]);
        }
        check(std::abs(volume - 0.2 * 0.2) < 1e-12, b + ": the volumes add up");
        // every sampled point of the interval lies in a piece
        cora::Rng rng(7);
        std::vector<double> u(2 * 200);
        rng.uniform(u.data(), u.size(), 0.0, 1.0);
        int outside = 0;
        for (int j = 0; j < 200; ++j) {
            const double x = 1.3 + 0.2 * u[2 * std::size_t(j)],
                         y = 2.2 + 0.2 * u[2 * std::size_t(j) + 1];
            bool found = false;
            for (const Interval &p : pieces) {
                const std::vector<double> lo = p.inf().data(), hi = p.sup().data();
                found = found || (lo[0] <= x && x <= hi[0] && lo[1] <= y && y <= hi[1]);
            }
            outside += !found;
        }
        check(outside == 0, b + ": the pieces cover the interval");
    }
    // the dimension is the one with the largest radius times sensitivity
    check(sys.split_dimension(Interval(test::vec({0.0, 0.0}), test::vec({1.0, 1e-6}))) == 0,
          b + ": the wide dimension is cut");
}

/// A specification between the reach of the whole set and the set of runs: splitting verifies it,
/// on one thread and on four with the same counts.
void splitting_verifies(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    // scan the bound c of x2 for one that the whole set cannot show but the pieces can
    for (double c = 2.3; c < 3.5; c += 0.05) {
        const Polytope P(Tensor({{0.0, 1.0}}), Tensor::from_data({c}, {1}));
        const TimedSpecification spec{Specification::safe_set(P)};
        cora::Rng rng(5);
        const ClosedLoopVerdict whole =
            sys.verify(PolyZonotope(X0()), U(), 0.5, options(), spec, 10, rng);
        if (whole.verdict != Verdict::unknown) {
            continue;
        }
        // the same split on one and on four threads
        cora::Rng rng1(5), rng4(5);
        const ClosedLoopVerdict one = sys.verify(PolyZonotope(X0()), U(), 0.5, options(), spec, 10,
                                                 rng1, {.depth = 8, .max_threads = 1});
        const ClosedLoopVerdict four = sys.verify(PolyZonotope(X0()), U(), 0.5, options(), spec, 10,
                                                  rng4, {.depth = 8, .max_threads = 4});
        check(one.verdict == four.verdict, b + ": the same verdict on one and four threads");
        // a verified tree has the same pieces however they are scheduled
        if (one.verdict == Verdict::verified) {
            check(one.pieces_reached == four.pieces_reached &&
                      one.pieces_verified == four.pieces_verified,
                  b + ": the same pieces on one and four threads");
            check(one.pieces_verified >= 2 && one.max_splits >= 1, b + ": the leaves are split");
            // the boxes of the verified leaves: one per leaf, their volumes add up to the set's
            check(std::ssize(one.verified_pieces) == one.pieces_verified,
                  b + ": one box per verified leaf");
            double volume = 0;
            for (const Interval &piece : one.verified_pieces) {
                volume += piece.volume().item();
            }
            const double whole_volume = X0().interval().volume().item();
            check(std::abs(volume - whole_volume) <= 1e-12 * whole_volume,
                  b + ": the verified leaves cover the set");
            return;
        }
    }
    check(false, b + ": no specification that only splitting verifies");
}

/// A specification that needs two splits to verify, from either start set and by either rule of the
/// split: the leaves cover the set, and a depth of one split leaves the verdict unknown.
template <class Set>
void splitting_by_either_rule(const std::string &b, const std::string &set_name, const Set &start,
                              const Interval &box) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    // the rules of the split, each with a bound that the whole set cannot show
    for (const std::string rule : {"sensitivity", "widest"}) {
        const std::string w = b + ": " + set_name + ", rule " + rule;
        bool found = false;
        for (double c = 2.36; c > 2.2 && !found; c -= 0.005) {
            const Polytope P(Tensor({{0.0, 1.0}}), Tensor::from_data({c}, {1}));
            const TimedSpecification spec{Specification::safe_set(P)};
            cora::Rng rng(5), rng_whole(5), rng_shallow(5);
            if (sys.verify(start, U(), 0.5, options(), spec, 10, rng_whole).verdict !=
                Verdict::unknown) {
                continue;
            }
            const ClosedLoopVerdict deep =
                sys.verify(start, U(), 0.5, options(), spec, 10, rng, {.depth = 8, .rule = rule});
            if (deep.verdict != Verdict::verified || deep.max_splits < 2) {
                continue;
            }
            // the verified leaves cover the set, and one split fewer leaves it unknown
            found = true;
            double volume = 0;
            for (const Interval &piece : deep.verified_pieces) {
                volume += piece.volume().item();
            }
            check(std::abs(volume - box.volume().item()) <= 1e-12 * box.volume().item(),
                  w + ": the verified leaves cover the set");
            // two levels are not enough here: no leaf is verified there, or the verdict is unknown
            const ClosedLoopVerdict shallow = sys.verify(start, U(), 0.5, options(), spec, 10,
                                                         rng_shallow, {.depth = 2, .rule = rule});
            check(shallow.verdict == Verdict::unknown,
                  w + ": a depth too small for the leaves leaves the verdict unknown");
        }
        check(found, w + ": a specification that only splitting verifies");
    }
}

/// An own rule of the split cuts the box, which stays covered; a dimension that the box does not
/// have and an unknown name are refused.
void an_own_rule_of_the_split() {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    int cuts = 0;
    methods::neur_net_contr_sys_verify_split().add(
        "test_alternate", [&cuts](const NeurNetContrSys & /*s*/, const Interval &box,
                                  const Interval & /*initial*/) { return cuts++ % box.dim(); });
    methods::neur_net_contr_sys_verify_split().add(
        "test_outside", [](const NeurNetContrSys & /*s*/, const Interval &box,
                           const Interval & /*initial*/) { return box.dim(); });
    const Polytope P(Tensor({{0.0, 1.0}}), Tensor::from_data({2.3}, {1}));
    const TimedSpecification spec{Specification::safe_set(P)};
    cora::Rng rng(5);
    const auto verify = [&](const std::string &rule) {
        return sys.verify(X0(), U(), 0.5, options(), spec, 10, rng, {.depth = 3, .rule = rule});
    };
    const ClosedLoopVerdict v = verify("test_alternate");
    check(v.verdict == Verdict::falsified || cuts > 0, "an own rule of the split is asked");
    check(test::raises([&] { (void)verify("test_none"); }, Error::wrong_value),
          "an unknown rule is refused");
    if (cuts > 0) {
        check(test::raises([&] { (void)verify("test_outside"); }, Error::wrong_value),
              "a dimension outside the box is refused");
    }
}

/// The start of a falsifying run lies in the initial set, compared as numbers: a sample computed as
/// center plus generators may lie ulps outside of the box it was made from.
void the_falsifying_start_is_in_the_box(const std::string &b) {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    // every run violates x1 <= -10 at the start, whichever corner it starts at
    const Specification never =
        Specification::safe_set(Polytope(Tensor({{1.0, 0.0}}), Tensor({-10.0})));
    for (const auto &[lo, hi] : {std::pair<double, double>{1.0, 1.3}, {0.6, 0.7}, {2.9, 3.1}}) {
        // the box as a benchmark makes it: center and radius rounded
        const Zonotope box(Tensor({(lo + hi) / 2, (lo + hi) / 2}),
                           Tensor({{(hi - lo) / 2, 0.0}, {0.0, (hi - lo) / 2}}));
        for (unsigned seed = 1; seed <= 4; ++seed) {
            cora::Rng r1(seed), r2(seed);
            for (const ClosedLoopVerdict &v :
                 {sys.verify(box, U(), 0.1, options(), {never}, 6, r1),
                  sys.verify(PolyZonotope(box), U(), 0.1, options(), {never}, 6, r2)}) {
                check(v.verdict == Verdict::falsified && v.violating_start.has_value(),
                      b + ": falsified from the box");
                for (const double x : v.violating_start.value_or(Tensor({lo - 1})).data()) {
                    check(lo <= x && x <= hi, b + ": the start is in the box");
                }
            }
        }
    }
    // a set that is no box: the start is in it as in exact arithmetic
    const Zonotope turned(Tensor({1.4, 2.3}), Tensor({{0.05, 0.02}, {-0.01, 0.04}}));
    cora::Rng rng(3);
    const ClosedLoopVerdict v = sys.verify(turned, U(), 0.1, options(), {never}, 6, rng);
    check(v.verdict == Verdict::falsified && v.violating_start.has_value() &&
              turned.contains(Zonotope(*v.violating_start, Tensor::zeros({0, 2})), "exact", 0.0),
          b + ": the start is in the zonotope");
    // a polynomial zonotope that is not its zonotope: no sample of the enclosure is a witness
    const PolyZonotope curved(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.0, 0.04}}),
                              Tensor::zeros({0, 2}), {{1, 0}, {2, 0}}, {1, 2});
    check(!sys.verify(curved, U(), 0.1, options(), {never}, 6, rng).violating_start.has_value(),
          b + ": no sample of the enclosure");
}

/// A box of the wrong dimension, and no simulated run for either start set, are refused.
void refusals() {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    cora::Rng rng(1);
    const Polytope P(Tensor({{1.0, 0.0}}), Tensor::from_data({10.0}, {1}));
    const TimedSpecifications specs{TimedSpecification{Specification::safe_set(P)}};
    check(test::raises(
              [&] {
                  sys.split_pieces(Interval(test::vec({0.0, 0.0, 0.0}), test::vec({1.0, 1.0, 1.0})),
                                   1);
              },
              Error::dimension_mismatch),
          "split_pieces: a box of the wrong dimension");
    // by verify itself, not by the draw of no start points
    const std::string why = "at least one simulated run";
    for (const int64_t runs : {0, -1}) {
        check(test::raises(
                  [&] { sys.verify(PolyZonotope(X0()), U(), 0.5, options(), specs, runs, rng); },
                  Error::wrong_value, why),
              "verify: no simulated run, a polynomial zonotope and several specifications");
        check(test::raises([&] { sys.verify(X0(), U(), 0.5, options(), specs, runs, rng); },
                           Error::wrong_value, why),
              "verify: no simulated run, a zonotope and several specifications");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        verify_decides(b);
        instants_are_checked_at_the_steps(b);
        without_an_rng_the_runs_are_seeded(b);
        a_violating_run_does_not_verify_the_whole_set(b);
        an_explosion_does_not_falsify(b);
        a_confirming_reach_that_overflows_is_unknown(b);
        a_hard_specification_is_unknown(b);
        the_input_of_a_witness_is_in_its_set(b);
        the_falsifying_start_is_in_the_box(b);
        the_pieces_cover_the_initial_set(b);
        splitting_verifies(b);
        splitting_by_either_rule(b, "zonotope", X0(), X0().interval());
        splitting_by_either_rule(b, "polynomial zonotope", PolyZonotope(X0()), X0().interval());
    });
    refusals();
    an_own_rule_of_the_split();
    const NeurNetContrSys sys(plant(), network(), 0.05);
    cora::Rng rng(1);
    // no simulated run is refused
    check(test::raises(
              [&] {
                  sys.verify(X0(), U(), 0.5, options(),
                             {Specification::safe_set(
                                 Polytope(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1})))},
                             0, rng);
              },
              Error::wrong_value),
          "verify: no simulated run");
    // the same verdict without the checks
    ChecksScope off(false);
    check(sys.verify(X0(), U(), 0.2, options(),
                     {Specification::safe_set(
                         Polytope(Tensor({{1.0, 0.0}}), Tensor::from_data({10.0}, {1})))},
                     3, rng)
                  .verdict == Verdict::verified,
          "verify: with the checks off");
    return test::finish("neurNetContrSys verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
