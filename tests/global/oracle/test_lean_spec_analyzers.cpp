// test_lean_spec_analyzers - RTL, polytope2stl, in and the analyzers against the CORALean oracle
//
// Bit for bit at nearest, the structure of every formula and signal: random RTL formulas over STL
// leaves (rtl, and, or, next by multiples of 0.5, a shift off them refused on both sides), the
// formula of random polytopes with zero and unit entries and equality rows, of a box, a zonotope
// and a polytope (in), and the signals of random box propositions (a coordinate or both, some in a
// location only) along random trajectories and over random reachable sets of boxes: single steps,
// one branch, and a tree whose branches the analyzer follows from copies, with and without masks;
// and the verdict of the online analyzer of random formulas, after each of random boxes observed
// in turn and after a forced propagation, at several propagation frequencies, with and without
// dropping. The times are compared exactly; the random boxes do not touch, where the oracle's
// IsDisjoint may keep one margin.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// ORACLE: specification/@rtl/rtl.m
// ORACLE: specification/@rtl/and.m
// ORACLE: specification/@rtl/or.m
// ORACLE: specification/@rtl/next.m
// ORACLE: specification/@stl/polytope2stl.m
// ORACLE: specification/@stl/in.m
// ORACLE: specification/@stl/convert2set.m
// ORACLE: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
// ORACLE: specification/trajectoryAnalyzer.m:analyze
// ORACLE: specification/reachSetAnalyzer.m:reachSetAnalyzer
// ORACLE: specification/reachSetAnalyzer.m:analyzeTimeInterval
// ORACLE: specification/reachSetAnalyzer.m:analyzeSingle
// ORACLE: specification/reachSetAnalyzer.m:analyze
// ORACLE: specification/reachSetAnalyzer.m:signals
// ORACLE: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// ORACLE: specification/onlineReachSetAnalyzer.m:observeSet
// ORACLE: specification/onlineReachSetAnalyzer.m:forcePropagation
// ORACLE: specification/onlineReachSetAnalyzer.m:getVerdict

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/analyzer.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/trajectory_analyzer.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using cora::dynamics::ReachSet;
using cora::dynamics::Trajectory;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A whole number in [0, k).
int aux_pick(oracle::Random &rnd, int k) {
    return std::min(k - 1, static_cast<int>(rnd.uniform(0.0, static_cast<double>(k))));
}

/// The same wire form, under the name `what`.
void aux_same(const std::string &what, const cora::Json &mine, const cora::Json &theirs) {
    const bool ok = mine.dump() == theirs.dump();
    if (!ok) {
        std::cerr << "  " << what << ":\n    CORA.cpp " << mine.dump() << "\n    oracle   "
                  << theirs.dump() << "\n";
    }
    test::check(ok, what + ": the oracle's structure");
}

/// The operand `key` holding a wire form.
lean::Operand aux_operand(const char *key, const cora::Json &j) { return {key, lean::Wire(j, "")}; }


// Random formulas ---------------------------------------------------------------------------------

/// A random STL leaf over x1, x2: a comparison, true or false.
Stl aux_leaf(oracle::Random &rnd, const std::vector<StlExpr> &x) {
    switch (aux_pick(rnd, 4)) {
    case 0:
        return Stl(aux_pick(rnd, 2) == 0);
    case 1:
        return x[0] < rnd.scalar();
    case 2:
        return x[1].times(StlExpr(rnd.scalar())) >= rnd.scalar();
    default:
        return x[0].plus(x[1]) <= rnd.scalar();
    }
}

/// A random RTL formula of the given depth, the shifts multiples of 0.5.
Rtl aux_rtl(oracle::Random &rnd, const std::vector<StlExpr> &x, int depth) {
    if (depth == 0) {
        return Rtl(aux_leaf(rnd, x));
    }
    const Rtl a = aux_rtl(rnd, x, depth - 1);
    switch (aux_pick(rnd, 3)) {
    case 0:
        return a.and_(aux_rtl(rnd, x, depth - 1));
    case 1:
        return a.or_(aux_rtl(rnd, x, depth - 1));
    default:
        return a.next(0.5 * aux_pick(rnd, 6));
    }
}


// Random propositions and sets --------------------------------------------------------------------

/// A random box of dimension n in [-1, 1]^n with sides in [0.1, 1.1].
Interval aux_box(oracle::Random &rnd, int64_t n) {
    std::vector<double> lo, hi;
    for (int64_t i = 0; i < n; ++i) {
        lo.push_back(rnd.uniform(-1.0, 0.5));
        hi.push_back(lo.back() + rnd.uniform(0.1, 1.1));
    }
    return Interval(Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n}));
}

/// Two or three random box propositions over 2 coordinates: both, or one of them; some only in
/// location 1 (0-based).
std::map<std::string, AtomicProposition> aux_aps(oracle::Random &rnd) {
    std::map<std::string, AtomicProposition> aps;
    const int k = 2 + aux_pick(rnd, 2);
    for (int i = 0; i < k; ++i) {
        const int kind = aux_pick(rnd, 3);
        std::vector<int64_t> locs;
        if (aux_pick(rnd, 3) == 0) {
            locs = {1};
        }
        const std::optional<std::vector<int64_t>> dims =
            kind == 2 ? std::nullopt
                      : std::optional<std::vector<int64_t>>(std::vector<int64_t>{kind});
        aps.emplace("p" + std::to_string(i),
                    AtomicProposition(Set(aux_box(rnd, kind == 2 ? 2 : 1)), dims, locs));
    }
    return aps;
}

/// A random Boolean signal over [0, dur] with up to four pieces.
FiniteSignal<bool> aux_mask(oracle::Random &rnd, double dur) {
    std::vector<double> t;
    std::vector<bool> v;
    bool value = aux_pick(rnd, 2) == 0;
    const int pieces = 1 + aux_pick(rnd, 4);
    for (int i = 1; i <= pieces; ++i) {
        t.push_back(i == pieces ? dur : dur * (i + rnd.uniform(-0.3, 0.3)) / pieces);
        v.push_back(value);
        value = !value;
    }
    return FiniteSignal<bool>(t, v);
}

/// Random masks for some of the propositions.
std::map<std::string, FiniteSignal<bool>>
aux_masks(oracle::Random &rnd, const std::map<std::string, AtomicProposition> &aps, double dur) {
    std::map<std::string, FiniteSignal<bool>> masks;
    for (const auto &[name, ap] : aps) {
        if (aux_pick(rnd, 3) == 0) {
            masks.emplace(name, aux_mask(rnd, dur));
        }
    }
    return masks;
}

/// A branch of boxes over the steps [t0 + k, t0 + k + 1], k < steps, in a random location.
ReachSet<Set> aux_branch(oracle::Random &rnd, double t0, int steps, int64_t parent) {
    ReachSet<Set> R;
    for (int k = 0; k < steps; ++k) {
        R.time_interval.emplace_back(aux_box(rnd, 2));
        R.time_interval_times.push_back({t0 + k, t0 + k + 1});
    }
    R.location = aux_pick(rnd, 2);
    R.parent = parent;
    return R;
}

/// The request of a reachSetAnalyzer op: the propositions, the duration, the masks, more.
lean::Reply aux_ask(const char *op, const std::map<std::string, AtomicProposition> &aps, double dur,
                    const std::map<std::string, FiniteSignal<bool>> &masks,
                    std::vector<lean::Operand> more) {
    cora::Json m = cora::Json::object();
    for (const auto &[name, s] : masks) {
        m.set(name, lean::finite_json(s));
    }
    more.insert(more.begin(),
                {lean::Operand{"n", lean::Wire(2)}, aux_operand("aps", lean::aps_json(aps)),
                 lean::Operand{"dur", lean::Wire(dur)}, aux_operand("masks", m)});
    return lean::ask(op, more);
}


// The cases ---------------------------------------------------------------------------------------

/// rtl, and, or and next of random formulas; a shift off the multiples of 0.5 refused.
void aux_rtl_cases(oracle::Random &rnd) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    for (int trial = 0; trial < 20; ++trial) {
        // the leaf, then the connectives of two formulas
        const Stl phi = aux_leaf(rnd, x);
        aux_same("rtl", lean::rtl_json(Rtl(phi)),
                 lean::ask("rtl.rtl", {{"n", 2}, aux_operand("phi", lean::stl_json(phi))})
                     .get<cora::Json>("psi"));
        const Rtl a = aux_rtl(rnd, x, 2), b = aux_rtl(rnd, x, 2);
        const auto ask2 = [&](const char *op) {
            return lean::ask(op, {{"n", 2},
                                  aux_operand("lhs", lean::rtl_json(a)),
                                  aux_operand("rhs", lean::rtl_json(b))})
                .get<cora::Json>("psi");
        };
        aux_same("and", lean::rtl_json(a.and_(b)), ask2("rtl.and"));
        aux_same("or", lean::rtl_json(a.or_(b)), ask2("rtl.or"));
        // a shift by a multiple of 0.5, and one between two
        const double t = 0.5 * aux_pick(rnd, 8);
        const auto next = [&](double time) {
            return lean::ask("rtl.next", {{"n", 2},
                                          aux_operand("psi", lean::rtl_json(a)),
                                          {"time", lean::Wire(time)}})
                .get<cora::Json>("psi");
        };
        aux_same("next", lean::rtl_json(a.next(t)), next(t));
        const double off = t + rnd.uniform(0.1, 0.4);
        test::check(test::raises([&] { (void)a.next(off); }, Error::wrong_value),
                    "next: CORA.cpp refuses a shift off the multiples of 0.5");
        bool refused = false;
        try {
            (void)next(off);
        } catch (const std::exception &) {
            refused = true;
        }
        test::check(refused, "next: the oracle refuses a shift off the multiples of 0.5");
    }
}

/// polytope2stl of random polytopes, entries 0 and 1 among them, with and without equalities.
void aux_polytope_cases(oracle::Random &rnd) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    for (int trial = 0; trial < 20; ++trial) {
        const auto entry = [&] {
            const int k = aux_pick(rnd, 4);
            return k == 0 ? 0.0 : k == 1 ? 1.0 : rnd.scalar();
        };
        // the inequality rows, and some equality rows
        const int64_t m = 1 + aux_pick(rnd, 3), me = aux_pick(rnd, 2);
        std::vector<double> a, b, ae, be;
        for (int64_t i = 0; i < 2 * m; ++i) {
            a.push_back(entry());
        }
        for (int64_t i = 0; i < m; ++i) {
            b.push_back(rnd.scalar());
        }
        for (int64_t i = 0; i < 2 * me; ++i) {
            ae.push_back(entry());
        }
        for (int64_t i = 0; i < me; ++i) {
            be.push_back(rnd.scalar());
        }
        const Tensor A = Tensor::from_data(a, {m, 2}), B = Tensor::from_data(b, {m, 1});
        std::vector<lean::Operand> ops{
            {"n", lean::Wire(2)}, {"A", lean::Wire(A)}, {"b", lean::Wire(B)}};
        // the formula of CORA.cpp, and of the oracle
        Stl phi(true);
        if (me == 0) {
            phi = Stl::polytope2stl(x, Polytope(A, Tensor::from_data(b, {m})));
        } else {
            const Tensor Ae = Tensor::from_data(ae, {me, 2});
            phi = Stl::polytope2stl(
                x, Polytope(A, Tensor::from_data(b, {m}), Ae, Tensor::from_data(be, {me})));
            ops.push_back({"Ae", lean::Wire(Ae)});
            ops.push_back({"be", lean::Wire(Tensor::from_data(be, {me, 1}))});
        }
        aux_same("polytope2stl", lean::stl_json(phi),
                 lean::ask("stl.polytope2stl", ops).get<cora::Json>("phi"));
    }
}

/// in of random boxes, zonotopes in general position and polytopes in two dimensions.
/// The data of the rows A and b of a polytope's wire form.
cora::Json aux_rows(const cora::Json &A, const cora::Json &b) {
    cora::Json j = cora::Json::object();
    return j.set("A", A.at("data")).set("b", b.at("data"));
}

/// The polytope of random linear predicates against the oracle's (bit for bit on lean).
void aux_convert2set_cases(oracle::Random &rnd) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 3);
    for (int trial = 0; trial < 20; ++trial) {
        // a conjunction of comparisons of sums, differences and scaled variables
        std::optional<Stl> phi;
        for (int k = 0, m = 1 + aux_pick(rnd, 3); k < m; ++k) {
            const StlExpr a = StlExpr(rnd.scalar()) * x[aux_pick(rnd, 3)];
            const StlExpr b = x[aux_pick(rnd, 2)] * StlExpr(rnd.scalar()) + StlExpr(rnd.scalar());
            const StlExpr l = aux_pick(rnd, 2) == 0 ? a + b : a - b;
            const StlExpr r = aux_pick(rnd, 2) == 0 ? StlExpr(rnd.scalar()) : x[2] - a;
            const int c = aux_pick(rnd, 4);
            const Stl comp = c == 0 ? l < r : c == 1 ? l <= r : c == 2 ? l > r : l >= r;
            phi = phi ? phi->and_(comp) : comp;
        }
        // its polytope here and the oracle's: the coefficients round, so bit for bit on lean
        const Polytope P = phi->convert2set().as<Polytope>();
        const lean::Reply r =
            lean::ask("stl.convert2set",
                      {{"n", lean::Wire(3)}, {"phi", lean::Wire(lean::stl_json(*phi), "")}});
        const cora::Json theirs = r.get<cora::Json>("P");
        if (oracle::pass() == "lean") {
            aux_same("convert2set", aux_rows(lean::Wire(P.A()).json, lean::Wire(P.b()).json),
                     aux_rows(theirs.at("A"), theirs.at("b")));
        }
    }
}

void aux_in_cases(oracle::Random &rnd) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    for (int trial = 0; trial < 10; ++trial) {
        const auto ask = [&](lean::Operand set) {
            return lean::ask("stl.in",
                             {{"n", lean::Wire(2)}, std::move(set), {"p", lean::Wire(20)}})
                .get<cora::Json>("phi");
        };
        // a box, a zonotope with 2 to 5 generators, and the polytope of a zonotope as rows
        const Interval I = rnd.box(2);
        aux_same("in (box)", lean::stl_json(Stl::in(x, Set(I))), ask({"I", lean::Wire(I)}));
        const Zonotope Z = rnd.zonotope(2, 2 + aux_pick(rnd, 4));
        // the facet offsets are rounded: bit for bit on lean, the backends by zonotope.polytope
        if (oracle::pass() == "lean") {
            aux_same("in (zonotope)", lean::stl_json(Stl::in(x, Set(Z))),
                     ask({"Z", lean::Wire(Z)}));
        }
        const Polytope P(rnd.matrix(3, 2), Tensor::from_data({1.0, 2.0, 0.5}, {3}));
        aux_same("in (polytope)", lean::stl_json(Stl::in(x, Set(P))), ask({"P", lean::Wire(P)}));
    }
}

/// The signals along random trajectories, with and without locations.
void aux_trajectory_cases(oracle::Random &rnd) {
    for (int trial = 0; trial < 20; ++trial) {
        const auto aps = aux_aps(rnd);
        // K random time points and states in [-1.5, 1.5]^2
        const int64_t K = 2 + aux_pick(rnd, 6);
        std::vector<double> t{0.0}, x, xs;
        for (int64_t k = 1; k < K; ++k) {
            t.push_back(t.back() + rnd.uniform(0.1, 1.0));
        }
        for (int64_t k = 0; k < 2 * K; ++k) {
            x.push_back(rnd.uniform(-1.5, 1.5));
        }
        Trajectory traj(std::nullopt, Tensor::from_data(x, {1, 1, K, 2}), std::nullopt, t);
        std::vector<lean::Operand> ops{{"n", lean::Wire(2)},
                                       aux_operand("aps", lean::aps_json(aps)),
                                       {"x", lean::Wire(Tensor::from_data(x, {K, 2}))}};
        cora::Json times = cora::Json::array();
        for (const double tk : t) {
            times.push(lean::Tensor::encode(tk));
        }
        ops.push_back(aux_operand("t", times));
        // the locations of every other trajectory, 0 or 1 (CORA's 1 or 2)
        if (trial % 2 == 1) {
            std::vector<double> loc;
            cora::Json locs = cora::Json::array();
            for (int64_t k = 0; k < K; ++k) {
                loc.push_back(aux_pick(rnd, 2));
                locs.push(cora::Json(static_cast<int64_t>(loc.back()) + 1));
            }
            traj = traj.with_locations(Tensor::from_data(loc, {1, K}));
            ops.push_back(aux_operand("loc", locs));
        }
        aux_same("trajectoryAnalyzer", lean::signals_json(TrajectoryAnalyzer(aps, traj).analyze()),
                 lean::ask("trajectoryAnalyzer.analyze", ops).get<cora::Json>("sigs"));
    }
}

/// The constructor, steps, a branch and a tree of branches of boxes, some with masks.
void aux_reach_cases(oracle::Random &rnd) {
    for (int trial = 0; trial < 16; ++trial) {
        const auto aps = aux_aps(rnd);
        const double dur = 4.0;
        const auto masks = aux_masks(rnd, aps, dur);
        // the analyzer before any step
        ReachSetAnalyzer a(aps, dur, masks);
        aux_same("reachSetAnalyzer", lean::signals_json(a.signals()),
                 aux_ask("reachSetAnalyzer.reachSetAnalyzer", aps, dur, masks, {})
                     .get<cora::Json>("sigs"));
        // random steps, each a box over a random interval in [0, dur]
        cora::Json steps = cora::Json::array();
        for (int k = 0; k < 4; ++k) {
            const Interval S = aux_box(rnd, 2);
            const double lo = rnd.uniform(0.0, 3.0), hi = lo + rnd.uniform(0.1, 1.0);
            const int64_t loc = aux_pick(rnd, 2);
            a.analyze_time_interval(Set(S), loc, StlInterval(lo, hi));
            cora::Json step = cora::Json::object();
            step.set("hi", lean::Tensor::encode(hi)).set("lo", lean::Tensor::encode(lo));
            steps.push(
                step.set("loc", cora::Json(loc + 1)).set("set", lean::Interval(S).to_json()));
        }
        for (const char *op :
             {"reachSetAnalyzer.analyzeTimeInterval", "reachSetAnalyzer.signals"}) {
            aux_same(op, lean::signals_json(a.signals()),
                     aux_ask(op, aps, dur, masks, {aux_operand("steps", steps)})
                         .get<cora::Json>("sigs"));
        }
        // one branch over [0, 3]
        const ReachSet<Set> R = aux_branch(rnd, 0.0, 3, -1);
        ReachSetAnalyzer b(aps, dur, masks);
        b.analyze_single(R);
        aux_same("analyzeSingle", lean::signals_json(b.signals()),
                 aux_ask("reachSetAnalyzer.analyzeSingle", aps, dur, masks,
                         {aux_operand("R", lean::branch_json(R))})
                     .get<cora::Json>("sigs"));
        // a tree: a root over [0, 2], two children over [2, 3], a grandchild over [3, 4]
        const std::vector<ReachSet<Set>> tree = {
            aux_branch(rnd, 0.0, 2, -1), aux_branch(rnd, 2.0, 1, 0), aux_branch(rnd, 2.0, 1, 0),
            aux_branch(rnd, 3.0, 1, 1 + aux_pick(rnd, 2))};
        // CORA.cpp's signals of every branch, against the oracle's
        cora::Json mine = cora::Json::array();
        for (const auto &sigs : ReachSetAnalyzer(aps, dur, masks).analyze(tree)) {
            mine.push(lean::signals_json(sigs));
        }
        aux_same("analyze", mine,
                 aux_ask("reachSetAnalyzer.analyze", aps, dur, masks,
                         {aux_operand("R", lean::reach_json(tree))})
                     .get<cora::Json>("branches"));
    }
}

/// A random formula of the given depth over the propositions aps: not, and, or, until, finally,
/// globally, release.
Stl aux_online_formula(oracle::Random &rnd, const std::map<std::string, AtomicProposition> &aps,
                       int depth) {
    // a proposition, or an operator over smaller formulas
    if (depth == 0 || aux_pick(rnd, 4) == 0) {
        auto it = aps.begin();
        std::advance(it, aux_pick(rnd, static_cast<int>(aps.size())));
        return Stl::proposition(it->first, it->second);
    }
    // the first operand and a window in quarters
    const Stl a = aux_online_formula(rnd, aps, depth - 1);
    const double lo = 0.25 * aux_pick(rnd, 4);
    const StlInterval I(lo, lo + 0.25 * (1 + aux_pick(rnd, 4)));
    switch (aux_pick(rnd, 7)) {
    case 0:
        return a.not_();
    case 1:
        return a.and_(aux_online_formula(rnd, aps, depth - 1));
    case 2:
        return a.or_(aux_online_formula(rnd, aps, depth - 1));
    case 3:
        return a.until(aux_online_formula(rnd, aps, depth - 1), I);
    case 4:
        return a.finally(I);
    case 5:
        return a.globally(I);
    default:
        return a.release(aux_online_formula(rnd, aps, depth - 1), I);
    }
}

/// The verdict of the online analyzer after each of random boxes, then after the forced
/// propagation.
void aux_online_cases(oracle::Random &rnd) {
    for (int trial = 0; trial < 24; ++trial) {
        const auto aps = aux_aps(rnd);
        const Stl phi = aux_online_formula(rnd, aps, 3);
        const int64_t freq = aux_pick(rnd, 3);
        const bool drop = aux_pick(rnd, 2) == 0;
        OnlineReachSetAnalyzer a(phi, freq, drop);
        // the steps [k/4, (k+1)/4), the last closed, each a box in a random location
        const int K = 1 + aux_pick(rnd, 8);
        cora::Json obs = cora::Json::array();
        for (int k = 0; k < K; ++k) {
            const Interval S = aux_box(rnd, 2);
            const StlInterval I(0.25 * k, 0.25 * (k + 1), true, k + 1 == K);
            const int64_t loc = aux_pick(rnd, 2);
            a.observe_set(Set(S), I, loc);
            cora::Json o = cora::Json::object();
            o.set("I", lean::stl_json(I)).set("loc", cora::Json(loc + 1));
            obs.push(o.set("set", lean::Interval(S).to_json()));
            // the verdict after the first k + 1 observations, and after the forced propagation
            const auto ask = [&](bool force) {
                return lean::ask("onlineReachSetAnalyzer.getVerdict",
                                 {{"n", lean::Wire(2)},
                                  aux_operand("aps", lean::aps_json(aps)),
                                  aux_operand("phi", lean::online_json(phi.desugar())),
                                  {"propFreq", lean::Wire(freq)},
                                  {"drop", lean::Wire(drop)},
                                  {"eps", lean::Wire(machine_eps())},
                                  aux_operand("obs", obs),
                                  {"force", lean::Wire(force)}});
            };
            // the same verdict and count, and after the last step the forced propagation
            const lean::Reply r = ask(false);
            test::check(static_cast<int64_t>(a.get_verdict()) ==
                                r.get<cora::Json>("verdict").integer() &&
                            a.num_observations() == r.get<cora::Json>("numObservations").integer(),
                        "online: the oracle's verdict after an observation");
            if (k + 1 == K) {
                a.force_propagation();
                test::check(static_cast<int64_t>(a.get_verdict()) ==
                                ask(true).get<cora::Json>("verdict").integer(),
                            "online: the oracle's verdict after the forced propagation");
            }
        }
    }
}

/// The wire forms that need no oracle: refusals of what the oracle's analyzers do not read (a set
/// other than a box, an STL kind other than the online analyzer's), the false leaf, and the signals
/// of Kleene values.
void aux_wire_form_cases() {
    const Tensor lo = Tensor::from_data({0.0, 0.0}, {2});
    const Tensor hi = Tensor::from_data({1.0, 1.0}, {2});
    std::map<std::string, AtomicProposition> boxes;
    boxes.emplace("p", AtomicProposition(Set(Interval(lo, hi))));
    test::check(lean::aps_json(boxes).size() == 1, "aps_json: a box");
    std::map<std::string, AtomicProposition> zonos;
    zonos.emplace("p", AtomicProposition(Set(Zonotope(Interval(lo, hi)))));
    test::check(test::throws([&] { lean::aps_json(zonos); }), "aps_json: a zonotope is refused");
    test::check(lean::online_json(Stl(false)).at("op") == Json("false"), "online_json: false");
    const Stl eventually = Stl(true).finally(StlInterval(0.0, 1.0));
    test::check(test::throws([&] { lean::online_json(eventually); }),
                "online_json: finally (not desugared) is refused");
    const FiniteSignal<Kleene> k({1.0, 2.0}, {Kleene::true_, Kleene::unknown});
    test::check(lean::finite_json(k).size() > 0, "finite_json: Kleene values");
    std::map<std::string, FiniteSignal<Kleene>> ks;
    ks.emplace("p", k);
    test::check(lean::signals_json(ks).size() == 1, "signals_json: Kleene values");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the wire forms without the oracle, so that both test suites run them
    aux_wire_form_cases();
    if (!oracle::available()) {
        return test::finish("test_lean_spec_analyzers");
    }
    // the formulas of reachset temporal logic, and of a polytope
    oracle::run("rtl.next", aux_rtl_cases);
    oracle::run("stl.polytope2stl", aux_polytope_cases);
    oracle::run("stl.in", aux_in_cases);
    oracle::run("stl.convert2set", aux_convert2set_cases);
    // the analyzers of trajectories and of reachable sets
    oracle::run("trajectoryAnalyzer.analyze", aux_trajectory_cases);
    oracle::run("reachSetAnalyzer.analyze", aux_reach_cases);
    oracle::run("onlineReachSetAnalyzer.getVerdict", aux_online_cases);
    return test::finish("test_lean_spec_analyzers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
