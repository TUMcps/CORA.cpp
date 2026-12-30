// test_lean_spec_evaluate_signal - the signal of a formula against the CORALean oracle
//
// Stl::evaluate_signal against CORALean's Formula.evaluateExact over the exact rationals, on random
// desugared formulas over three propositions with random finite Kleene and Boolean signals, windows
// on the halves and from 2^-60, whose differences are no doubles: the same value at every probed
// double of [0, dur), among them the times of both and their neighbours; at dur the value just
// before. A signal of another formula differs.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/@stl/evaluateSignal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/analyzer.h"
#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::exact_at;
using signal_oracle::exact_time;
using signal_oracle::Time;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Signals = std::map<std::string, FiniteSignal<Kleene>>;

/// A whole number in [0, k).
int aux_pick(Rng &rng, int k) {
    return std::min(k - 1, static_cast<int>(rng.uniform(1, 0.0, k)[0]));
}

/// A proposition of the name.
Stl aux_prop(const std::string &name) {
    return Stl::proposition(name,
                            AtomicProposition(sets::Interval(test::vec({0}), test::vec({1}))));
}

/// A window on the halves, from 0 or above it, or from 2^-60.
StlInterval aux_window(Rng &rng) {
    const int a = aux_pick(rng, 4), b = a + aux_pick(rng, 4);
    const double tiny = aux_pick(rng, 4) == 0 ? std::ldexp(1.0, -60) : 0.0;
    return {0.5 * a + tiny, 0.5 * b + 2 * tiny};
}

/// A random desugared formula of the given depth.
Stl aux_formula(Rng &rng, int depth) {
    static const char *const names[] = {"P", "Q", "R"};
    if (depth == 0) {
        const int k = aux_pick(rng, 8);
        return k == 6 ? Stl(true) : k == 7 ? Stl(false) : aux_prop(names[k % 3]);
    }
    const Stl a = aux_formula(rng, depth - 1);
    switch (aux_pick(rng, 5)) {
    case 0:
        return a.not_();
    case 1:
        return a.and_(aux_formula(rng, depth - 1));
    case 2:
        return a.or_(aux_formula(rng, depth - 1));
    default:
        return a.until(aux_formula(rng, depth - 1), aux_window(rng));
    }
}

/// A random signal of the length with times on the halves, Boolean or Kleene.
FiniteSignal<Kleene> aux_signal(Rng &rng, double length, bool boolean) {
    const Kleene vals[] = {Kleene::false_, Kleene::true_, Kleene::unknown};
    const int n = boolean ? 2 : 3;
    std::vector<double> t;
    std::vector<Kleene> v;
    double end = 0;
    while (end < length) {
        end += 0.5 * (1 + aux_pick(rng, 4));
        int k = aux_pick(rng, n);
        if (!v.empty() && vals[k] == v.back()) {
            k = (k + 1) % n;
        }
        t.push_back(std::min(end, length));
        v.push_back(vals[k]);
    }
    return {t, v};
}

/// The Boolean signal of a Kleene signal without unknown values.
FiniteSignal<bool> aux_boolean(const FiniteSignal<Kleene> &s) {
    std::vector<bool> v;
    for (const Kleene x : s.value()) {
        v.push_back(x == Kleene::true_);
    }
    return {s.time(), v};
}

/// Whether the signal on [0, dur] has the oracle's value at every probed double.
template <class V>
bool aux_same(const FiniteSignal<V> &mine, double dur, const Json &theirs) {
    std::vector<Time> times;
    std::vector<double> probes = mine.time();
    probes.push_back(0);
    for (std::size_t k = 0; k < theirs["timePoints"].size(); ++k) {
        times.push_back(exact_time(theirs["timePoints"][k]));
        probes.push_back(times.back().below);
    }
    std::sort(probes.begin(), probes.end());
    bool same = true;
    for (std::size_t k = 0; k < probes.size(); ++k) {
        const double t = probes[k], next = k + 1 < probes.size() ? probes[k + 1] : dur;
        for (const double d : {t, std::nextafter(t, 0.0), std::nextafter(t, 2 * t + 1),
                               t / 2 + next / 2, std::nextafter(dur, 0.0)}) {
            if (d >= 0 && d < dur) {
                same = same &&
                       static_cast<int64_t>(mine.at(d)) == exact_at(times, theirs["values"], d);
            }
        }
    }
    // at dur the value just before, at 0 if dur is 0
    const double last = dur > 0 ? std::nextafter(dur, 0.0) : 0.0;
    return same && static_cast<int64_t>(mine.at(dur)) == exact_at(times, theirs["values"], last);
}

/// The oracle's exact signal of the formula on the signals.
Json aux_ask(const Stl &phi, const Signals &signals) {
    return signal_oracle::ask("kleeneSignal.evaluate",
                              {signal_oracle::operand("phi", lean::online_json(phi)),
                               signal_oracle::operand("signals", lean::signals_json(signals))},
                              "sig");
}

/// Random formulas, both forms of the evaluation; another formula is told apart.
void aux_run() {
    oracle::run("kleeneSignal.evaluate", [](oracle::Random &) {
        Rng rng(41000);
        int differ = 0;
        for (int k = 0; k < 120; ++k) {
            const Stl phi = aux_formula(rng, 1 + k % 3);
            const double dur = k % 10 == 0 ? 0.0 : 0.5 * aux_pick(rng, 8);
            const bool boolean = k % 4 == 0;
            Signals signals;
            std::map<std::string, FiniteSignal<bool>> bools;
            for (const char *name : {"P", "Q", "R"}) {
                const double length = std::max(dur + phi.maximum_time(), 0.5);
                signals.insert_or_assign(name, aux_signal(rng, length, boolean));
                if (boolean) {
                    bools.insert_or_assign(name, aux_boolean(signals.at(name)));
                }
            }
            const Json theirs = aux_ask(phi, signals);
            test::check(aux_same(phi.evaluate_signal(dur, signals), dur, theirs),
                        "evaluateSignal: " + phi.to_string());
            if (boolean) {
                // Boolean values are the codes of Kleene's false and true
                const FiniteSignal<bool> b = phi.evaluate_signal(dur, bools);
                std::vector<Kleene> v;
                for (const bool x : b.value()) {
                    v.push_back(x ? Kleene::true_ : Kleene::false_);
                }
                test::check(aux_same(FiniteSignal<Kleene>(b.time(), v), dur, theirs),
                            "evaluateSignal (Boolean): " + phi.to_string());
            }
            // the signal of the negation is refused
            differ += aux_same(phi.not_().evaluate_signal(dur, signals), dur, theirs) ? 0 : 1;
        }
        test::check(differ > 60, "evaluateSignal: the signals of other formulas are told apart");
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return test::finish("test_lean_spec_evaluate_signal");
    }
    aux_run();
    return test::finish("test_lean_spec_evaluate_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
