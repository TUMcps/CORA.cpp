// test_stl_until_half_open - every method reads until half-open
//
// phi U[a,b] psi holds at t if psi holds at some t' in t + [a, b] and phi on [t, t'), not at t'.
// Signals of one value per step, switching where the left operand fails exactly at the witness, and
// random formulas on random ones: the trace check, evaluate_signal, the finite until, the
// robustness and its encoding give what a direct evaluation on the samples gives; the sound methods
// on the reachable set of the same signal never claim more. The online analyzer on observations
// that leave the left operand false or unknown at one instant.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// PROPERTY: specification/@stl/modelCheckTrace.m
// PROPERTY: specification/@stl/evaluateSignal.m
// PROPERTY: specification/@stl/modelCheckReachSet.m
// PROPERTY: specification/@stl/robustness.m
// PROPERTY: specification/@stl/gradientRobustness.m
// PROPERTY: specification/signals/@finiteSignal/until.m
// PROPERTY: specification/onlineAnalyzerNode.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::ReachSet;
using cora::sets::Interval;
using cora::sets::Set;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSteps = 9; // samples 0, ..., 8; no formula looks past 8

/// A signal of two states, x[i][k] on [k, k + 1).
using Signal = std::vector<std::vector<double>>;

/// The formula at the sample k, computed from its definition.
bool holds(const Stl &phi, const Signal &x, int k) {
    switch (phi.kind()) {
    case StlKind::true_:
        return true;
    case StlKind::false_:
        return false;
    case StlKind::comparison: {
        const std::size_t i = phi.expr_lhs().index();
        const bool below = phi.cmp() == StlCmp::lt;
        return below ? x[i][std::size_t(k)] < 0 : x[i][std::size_t(k)] > 0;
    }
    case StlKind::not_:
        return !holds(phi.lhs(), x, k);
    case StlKind::and_:
        return holds(phi.lhs(), x, k) && holds(phi.rhs(), x, k);
    case StlKind::or_:
        return holds(phi.lhs(), x, k) || holds(phi.rhs(), x, k);
    case StlKind::next:
        return holds(phi.lhs(), x, k + int(phi.from()));
    default:
        break;
    }
    // finally, globally, until, release: a witness j, the left operand on the samples before it
    const StlKind kind = phi.kind();
    const bool dual = kind == StlKind::globally || kind == StlKind::release;
    const bool two = kind == StlKind::until || kind == StlKind::release;
    bool found = false;
    for (int j = k + int(phi.from()); j <= k + int(phi.to()) && !found; ++j) {
        bool before = true;
        for (int l = k; two && l < j; ++l) {
            before = before && holds(phi.lhs(), x, l) != dual;
        }
        found = before && holds(two ? phi.rhs() : phi.lhs(), x, j) != dual;
    }
    return found != dual;
}

/// The trace of the signal.
std::pair<Tensor, std::vector<double>> trace(const Signal &x) {
    std::vector<double> data, t;
    for (int k = 0; k < kSteps; ++k) {
        data.push_back(x[0][std::size_t(k)]);
        data.push_back(x[1][std::size_t(k)]);
        t.push_back(k);
    }
    return {Tensor::from_data(data, {kSteps, 2}), t};
}

/// The truth of every comparison of phi as finite signals on [0, kSteps - 1], by its text.
void signals_of(const Stl &phi, const Signal &x, std::map<std::string, FiniteSignal<bool>> &out) {
    if (phi.kind() == StlKind::comparison) {
        std::vector<double> t;
        std::vector<bool> v;
        for (int k = 0; k + 1 < kSteps; ++k) {
            const bool now = holds(phi, x, k);
            if (!v.empty() && v.back() == now) {
                t.back() = k + 1;
            } else {
                t.push_back(k + 1);
                v.push_back(now);
            }
        }
        out.emplace(phi.to_string(), FiniteSignal<bool>(t, v));
    } else if (phi.kind() != StlKind::true_ && phi.kind() != StlKind::false_) {
        signals_of(phi.lhs(), x, out);
        if (phi.kind() == StlKind::and_ || phi.kind() == StlKind::or_ ||
            phi.kind() == StlKind::until) {
            signals_of(phi.rhs(), x, out);
        }
    }
}

/// The reachable set of the signal: the point of each step and at its time.
ReachSet<Set> reach_set(const Signal &x) {
    ReachSet<Set> R;
    R.time_step = 1;
    for (int k = 0; k + 1 < kSteps; ++k) {
        const Tensor p = test::vec({x[0][std::size_t(k)], x[1][std::size_t(k)]});
        const Set s = Set(Interval(p, p));
        R.time_interval.push_back(s);
        R.time_point.push_back(s);
    }
    return R;
}

/// Every exact method against the direct evaluation; returns it.
bool agree(const Stl &phi, const Signal &x, const std::string &what) {
    const bool want = holds(phi, x, 0);
    const std::string name = what + ": " + phi.to_string();
    const auto [X, t] = trace(x);
    check(phi.model_check_trace(X, t) == want, name + ", model_check_trace");
    check((phi.robustness(X, t) > 0) == want, name + ", robustness");
    std::map<std::string, FiniteSignal<bool>> sigs;
    const Stl psi = phi.desugar();
    signals_of(psi, x, sigs);
    check(psi.evaluate_signal(0, sigs).at(0) == want, name + ", evaluate_signal");
    check(phi.eliminate_true_false().model_check_trace(X, t) == want, name + ", simplified");
    return want;
}

/// Whether the method claims no more than the truth, for phi and its negation; counts the shown.
void sound(const Stl &phi, const ReachSet<Set> &R, bool want, const std::string &what,
           std::map<std::string, int> &shown) {
    for (const std::string m : {"rtl", "signals", "incremental"}) {
        bool res = false;
        // rtl refuses a normal form that grows too large
        try {
            res = phi.model_check_reach_set(R, m);
        } catch (const cora::Error &) {
            check(m == "rtl", what + ": " + m + " refuses " + phi.to_string());
        }
        check(!res || want, what + ": " + phi.to_string() + ", " + m + " claims a false formula");
        shown[m] += res;
    }
}

const StlExpr kX1 = StlExpr::variable("x1", 0), kX2 = StlExpr::variable("x2", 1);

/// x1 < 0 holds before the step s and x1 > 0 from it: the left operand fails at the witness.
void switches(const std::string &b) {
    const Stl low = kX1<StlExpr(0.0), high = kX1> StlExpr(0.0);
    std::map<std::string, int> shown;
    for (int s = 0; s < 4; ++s) {
        Signal x(2, std::vector<double>(kSteps, 1.0));
        for (int k = 0; k < s; ++k) {
            x[0][std::size_t(k)] = -1;
        }
        for (int a = 0; a < 3; ++a) {
            for (int c = a; c < 4; ++c) {
                const Stl phi = low.until(high, StlInterval(a, c));
                const bool want = a <= s && s <= c;
                check(agree(phi, x, b) == want, b + ": switch at the witness " + phi.to_string());
                check(agree(~phi, x, b) != want, b + ": its negation");
                sound(phi, reach_set(x), want, b, shown);
                sound(~phi, reach_set(x), !want, b, shown);
                // the finite until is up only where true, and wherever true for a delay 0
                std::map<std::string, FiniteSignal<bool>> sigs;
                signals_of(phi, x, sigs);
                const bool up = sigs.at(low.to_string())
                                    .until(StlInterval(a, c), sigs.at(high.to_string()))
                                    .at(0);
                check(a == 0 ? up == want : !up || want, b + ": finite until " + phi.to_string());
            }
        }
    }
    // the example of the change: x1 = 1 throughout, x1 < 0 U[0, 1] x1 > 0
    const Signal one(2, std::vector<double>(kSteps, 1.0));
    const Stl now = low.until(high, StlInterval(0, 1));
    check(agree(now, one, b), b + ": the right operand now");
    const ReachSet<Set> R = reach_set(one);
    for (const std::string m : {"rtl", "signals", "incremental"}) {
        check(now.model_check_reach_set(R, m), b + ": the right operand now, " + m);
    }
    // true R[0, c] psi is psi now, not true
    const auto [X, t] = trace(one);
    for (const double a : {0.0, 1.0}) {
        const Stl phi = Stl(true).release(low, StlInterval(a, a + 1));
        check(phi.model_check_trace(X, t) == (a > 0) &&
                  phi.eliminate_true_false().model_check_trace(X, t) == (a > 0),
              b + ": " + phi.to_string());
    }
}

/// The smooth robustness does not read the left operand at the witness either.
void gradient(const std::string &b) {
    const Stl phi = (kX1 < StlExpr(0.0)).until(kX2 > StlExpr(0.0), StlInterval(1, 1));
    const auto [val, grad] =
        phi.gradient_robustness(Tensor({{-1.0, -1.0}, {1.0, 1.0}}), {0.0, 1.0});
    // the entries (sample, state) row by row
    const std::vector<double> g = grad.data();
    check(val > 0 && g[2] == 0 && g[0] != 0, b + ": the gradient at the witness");
}

/// An instant of the signals: p U[1, 1] q with q from 1, where p ends.
void instants(const std::string &b) {
    const Stl p = kX1<StlExpr(0.0), q = kX1> StlExpr(0.0);
    const Stl phi = p.until(q, StlInterval(1, 1));
    const std::map<std::string, FiniteSignal<Kleene>> sigs{
        {p.to_string(), FiniteSignal<Kleene>({1, 4}, {Kleene::true_, Kleene::false_})},
        {q.to_string(), FiniteSignal<Kleene>({1, 4}, {Kleene::false_, Kleene::true_})}};
    const FiniteSignal<Kleene> s = phi.evaluate_signal(2, sigs);
    check(s.at(0) == Kleene::true_ && s.at(0.5) == Kleene::false_, b + ": true at 0 alone");
    check((~phi).evaluate_signal(2, sigs).at(0) == Kleene::false_, b + ": its negation");
}

/// A random comparison, at most one Boolean or F, G, X above it.
Stl operand(Rng &rng) {
    const auto atom = [&] {
        const StlExpr x = rng.uniform(1, 0.0, 1.0)[0] < 0.5 ? kX1 : kX2;
        return rng.uniform(1, 0.0, 1.0)[0] < 0.5 ? x < StlExpr(0.0) : x > StlExpr(0.0);
    };
    const int op = int(rng.uniform(1, 0.0, 6.0)[0]);
    const double a = int(rng.uniform(1, 0.0, 2.0)[0]), c = a + int(rng.uniform(1, 0.0, 2.0)[0]);
    const Stl p = atom();
    return op == 0   ? p & atom()
           : op == 1 ? p | atom()
           : op == 2 ? p.finally(StlInterval(a, c))
           : op == 3 ? p.globally(StlInterval(a, c))
           : op == 4 ? ~p
                     : p;
}

/// Random formulas on random signals of few switches.
void random_cases(const std::string &b) {
    Rng rng(22);
    std::map<std::string, int> shown;
    int truths = 0;
    for (int n = 0; n < 300; ++n) {
        Signal x(2);
        for (std::vector<double> &xi : x) {
            double v = rng.uniform(1, 0.0, 1.0)[0] < 0.5 ? -1 : 1;
            for (int k = 0; k < kSteps; ++k) {
                v = rng.uniform(1, 0.0, 1.0)[0] < 0.3 ? -v : v;
                xi.push_back(v);
            }
        }
        // an until or a release of two operands, negated or with one more operand
        const double a = int(rng.uniform(1, 0.0, 3.0)[0]), c = a + int(rng.uniform(1, 0.0, 3.0)[0]);
        const Stl l = operand(rng), r = operand(rng);
        const bool dual = n % 3 == 0;
        Stl phi = dual ? l.release(r, StlInterval(a, c)) : l.until(r, StlInterval(a, c));
        phi = n % 5 == 0 ? ~phi : n % 7 == 0 ? phi & operand(rng) : phi;
        const bool want = agree(phi, x, b);
        truths += want;
        if (n % 4 == 0) {
            sound(phi, reach_set(x), want, b, shown);
        }
    }
    check(truths > 60 && truths < 240, b + ": both verdicts occur, " + std::to_string(truths));
    check(shown["rtl"] > 10 && shown["signals"] > 10 && shown["incremental"] > 10,
          b + ": the sound methods show some");
}

/// One observation: the box [lo, hi] of (x1, x2) over the times I.
struct Observation {
    StlInterval I;
    std::vector<double> lo, hi;
};

/// The verdict of the analyzer of phi after the observations.
FourValued verdict(const Stl &phi, const std::vector<Observation> &obs) {
    OnlineReachSetAnalyzer a(phi);
    for (const Observation &o : obs) {
        a.observe_set(Set(Interval(test::vec({o.lo[0], o.lo[1]}), test::vec({o.hi[0], o.hi[1]}))),
                      o.I);
    }
    return a.get_verdict();
}

/// The analyzer reads until half-open too: p false or unknown at the single instant 0.
void analyzer(const std::string &b) {
    const Set unit = Set(Interval(test::vec({-1.0}), test::vec({1.0})));
    const Stl p = Stl::proposition("p", AtomicProposition(unit, std::vector<int64_t>{0}));
    const Stl q = Stl::proposition("q", AtomicProposition(unit, std::vector<int64_t>{1}));
    const Stl phi = p.until(q, StlInterval(0, 3));
    const StlInterval at0(0, 0);
    // p false at 0 alone and q not there: false at once
    const std::vector<Observation> ended{{at0, {2.0, 2.0}, {3.0, 3.0}}};
    check(verdict(phi, ended) == FourValued::false_, b + ": analyzer, p false at the instant 0");
    check(verdict(~phi, ended) == FourValued::true_, b + ": analyzer, its negation");
    // unknown as each refinement; & and | of the four-valued signals would leave inconclusive
    const std::vector<Observation> open{{at0, {0.5, 2.0}, {1.5, 3.0}},
                                        {StlInterval(0, 1, false, false), {0.0, 2.0}, {0.5, 3.0}},
                                        {StlInterval(1, 2, true, false), {0.0, 0.5}, {0.5, 1.5}}};
    check(verdict(phi, open) == FourValued::unknown, b + ": analyzer, p unknown at the instant 0");
}

void run(const std::string &b) {
    switches(b);
    gradient(b);
    instants(b);
    analyzer(b);
    random_cases(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_until_half_open");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
