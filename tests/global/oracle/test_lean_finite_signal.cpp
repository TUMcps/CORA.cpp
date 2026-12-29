// test_lean_finite_signal - the finite signals against the CORALean oracle
//
// Bit for bit on Boolean and Kleene signals of one and several cells, with a first cell of length
// 0 or not, and on empty, point, touching and unbounded intervals: the constructor, the value at a
// time, the logic, the cut, the runs, the largest value, indicator, set and until. The times are
// compared exactly, so no number is rounded and every backend gives the same answer.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: specification/signals/@finiteSignal/at.m
// ORACLE: specification/signals/@finiteSignal/combine.m
// ORACLE: specification/signals/@finiteSignal/cutoff.m
// ORACLE: specification/signals/@finiteSignal/findIntervals.m
// ORACLE: specification/signals/@finiteSignal/finiteSignal.m
// ORACLE: specification/signals/@finiteSignal/indicator.m
// ORACLE: specification/signals/@finiteSignal/max.m
// ORACLE: specification/signals/@finiteSignal/set.m
// ORACLE: specification/signals/@finiteSignal/until.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/rng.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/finite_signal/finite_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::code;
using signal_oracle::operand;
using signal_oracle::wire;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The member `kleene` of a request: whether the values are Kleene's.
template <TruthValue V>
lean::Operand aux_kind() {
    return {"kleene", std::same_as<V, Kleene>};
}

/// The request of an operation of V: the kind and the operands.
template <TruthValue V>
std::vector<lean::Operand> aux_request(std::vector<lean::Operand> operands) {
    operands.push_back(aux_kind<V>());
    return operands;
}

/// The signals to test: one cell of each value, two cells (one of them of length 0), random ones.
template <TruthValue V>
std::vector<FiniteSignal<V>> aux_signals() {
    std::vector<FiniteSignal<V>> out;
    const std::vector<V> values = fin_test::all_values<V>();
    for (const V a : values) {
        out.push_back(FiniteSignal<V>({2.0}, {a}));
        out.push_back(FiniteSignal<V>({0.0}, {a}));
        for (const V b : values) {
            if (a != b) {
                out.push_back(FiniteSignal<V>({1.0, 2.0}, {a, b}));
                out.push_back(FiniteSignal<V>({0.0, 2.0}, {a, b}));
            }
        }
    }
    Rng rng(7);
    for (int k = 0; k < 12; ++k) {
        out.push_back(fin_test::random_signal<V>(rng));
    }
    return out;
}

/// The intervals to test: empty, points, half-lines, touching ends, past the duration, random.
std::vector<StlInterval> aux_intervals() {
    std::vector<StlInterval> out{StlInterval(),
                                 StlInterval(0.0),
                                 StlInterval(1.0),
                                 StlInterval(0, sig_test::kInf),
                                 StlInterval(1, 2),
                                 StlInterval(0, 1),
                                 StlInterval(2, 3),
                                 StlInterval(30, 40),
                                 StlInterval(1.5, sig_test::kInf)};
    Rng rng(11);
    for (int k = 0; k < 6; ++k) {
        out.push_back(sig_test::random_interval(rng));
    }
    return out;
}

/// The signal reply to `op`.
template <TruthValue V>
cora::Json aux_signal(const char *op, std::vector<lean::Operand> operands) {
    return signal_oracle::ask(op, aux_request<V>(std::move(operands)), "sig");
}

/// The truth value the oracle answers `op` with.
template <TruthValue V>
int64_t aux_value(const char *op, std::vector<lean::Operand> operands) {
    return lean::ask(op, aux_request<V>(std::move(operands))).template get<int64_t>("value");
}

/// The constructor, the value at a time, the cut and the runs.
template <TruthValue V>
void aux_queries() {
    const std::vector<FiniteSignal<V>> signals = aux_signals<V>();
    // the constructor, then the value at times of the range
    oracle::run("finiteSignal.finiteSignal", [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<V>(s),
                          aux_signal<V>("finiteSignal.finiteSignal",
                                        {operand("time", signal_oracle::wire_times(s.time())),
                                         operand("value", wire<V>(s.value()))}));
        }
    });
    oracle::run("finiteSignal.at", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const double t : fin_test::times(s.duration())) {
                oracle::check(
                    code<V>(s.at(t)),
                    aux_value<V>("finiteSignal.at", {operand("sig", wire<V>(s)), {"t", t}}));
            }
        }
    });
    // the signal cut at cell ends and between them
    oracle::run("finiteSignal.cutoff", [&](oracle::Random &) {
        for (const auto &s : signals) {
            std::vector<double> durations = s.time();
            durations.push_back(s.duration() / 3);
            durations.push_back(0.0);
            for (const double d : durations) {
                oracle::check(
                    wire<V>(s.cutoff(d)),
                    aux_signal<V>("finiteSignal.cutoff", {operand("sig", wire<V>(s)), {"dur", d}}));
            }
        }
    });
    // the runs of each value and of the values at least that large
    oracle::run("finiteSignal.findIntervals", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const V m : fin_test::all_values<V>()) {
                for (const bool at_least : {false, true}) {
                    const auto cond = [&](V v) { return at_least ? v >= m : v == m; };
                    oracle::check(
                        wire(s.find_intervals(cond)),
                        signal_oracle::ask(
                            "finiteSignal.findIntervals",
                            aux_request<V>({operand("sig", wire<V>(s)),
                                            {at_least ? "atLeast" : "match", code<V>(m)}}),
                            "intervals"));
                }
            }
        }
    });
}

/// The logic at every time, up to the shorter duration.
template <TruthValue V>
void aux_logic() {
    const std::vector<FiniteSignal<V>> signals = aux_signals<V>();
    oracle::run("finiteSignal.not", [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<V>(s.not_()),
                          aux_signal<V>("finiteSignal.not", {operand("sig", wire<V>(s))}));
        }
    });
    // each pair of a signal with three others, of the same and of other durations
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < signals.size(); ++i) {
        for (const std::size_t j : {i, (i + 1) % signals.size(), (i * 7 + 3) % signals.size()}) {
            pairs.emplace_back(i, j);
        }
    }
    for (const char *op : {"finiteSignal.and", "finiteSignal.or"}) {
        const bool conjunction = std::string(op) == "finiteSignal.and";
        oracle::run(op, [&](oracle::Random &) {
            for (const auto &[i, j] : pairs) {
                const FiniteSignal<V> mine =
                    conjunction ? signals[i].and_(signals[j]) : signals[i].or_(signals[j]);
                oracle::check(wire<V>(mine),
                              aux_signal<V>(op, {operand("sig", wire<V>(signals[i])),
                                                 operand("other", wire<V>(signals[j]))}));
            }
        });
    }
    // combine with every operation of the oracle
    oracle::run("finiteSignal.combine", [&](oracle::Random &) {
        std::vector<std::string> operations{"and", "or", "not"};
        if constexpr (std::same_as<V, bool>) {
            operations.emplace_back("xor");
        }
        for (const std::string &name : operations) {
            for (const auto &[i, j] : pairs) {
                const FiniteSignal<V> mine = FiniteSignal<V>::combine(
                    [&](V a, V b) {
                        return name == "and"   ? std::min(a, b)
                               : name == "or"  ? std::max(a, b)
                               : name == "not" ? negation(a)
                                               : static_cast<V>(a != b);
                    },
                    signals[i], signals[j]);
                oracle::check(
                    wire<V>(mine),
                    aux_signal<V>("finiteSignal.combine", {{"operation", name},
                                                           operand("sig", wire<V>(signals[i])),
                                                           operand("other", wire<V>(signals[j]))}));
            }
        }
    });
}

/// The largest value on an interval, and the signals set on one.
template <TruthValue V>
void aux_intervals_ops() {
    const std::vector<FiniteSignal<V>> signals = aux_signals<V>();
    const std::vector<StlInterval> intervals = aux_intervals();
    const std::vector<V> values = fin_test::all_values<V>();
    oracle::run("finiteSignal.max", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const StlInterval &I : intervals) {
                if (I.is_empty_object()) {
                    continue;
                }
                oracle::check(code<V>(s.max(I)),
                              aux_value<V>("finiteSignal.max", {operand("sig", wire<V>(s)),
                                                                operand("I", lean::stl_json(I))}));
            }
        }
    });
    // an interval of more than one point, inside and outside of the range
    oracle::run("finiteSignal.indicator", [&](oracle::Random &) {
        for (const double dur : {0.0, 1.0, 2.0, 3.5}) {
            for (const StlInterval &I : intervals) {
                for (const V v : values) {
                    if (I.is_empty_object() || !(I.lower() < I.upper())) {
                        continue;
                    }
                    oracle::check(
                        wire<V>(FiniteSignal<V>::indicator(dur, I, v)),
                        aux_signal<V>(
                            "finiteSignal.indicator",
                            {{"dur", dur}, operand("I", lean::stl_json(I)), {"val", code<V>(v)}}));
                }
            }
        }
    });
    // set on every interval that leaves more than one time of the signal
    oracle::run("finiteSignal.set", [&](oracle::Random &) {
        for (std::size_t i = 0; i < signals.size(); ++i) {
            const FiniteSignal<V> &s = signals[i];
            for (const StlInterval &I : intervals) {
                if (I.is_empty_object() ||
                    !(std::max(I.lower(), 0.0) < std::min(I.upper(), s.duration()))) {
                    continue;
                }
                const V v = values[i % values.size()];
                oracle::check(wire<V>(s.set(I, v)),
                              aux_signal<V>("finiteSignal.set", {operand("sig", wire<V>(s)),
                                                                 operand("I", lean::stl_json(I)),
                                                                 {"value", code<V>(v)}}));
            }
        }
    });
}

/// The until of signals of one duration, for every value of a witness above the least one.
template <TruthValue V>
void aux_until() {
    const std::vector<FiniteSignal<V>> signals = aux_signals<V>();
    const std::vector<StlInterval> intervals = aux_intervals();
    const std::vector<V> values = fin_test::all_values<V>();
    oracle::run("finiteSignal.until", [&](oracle::Random &) {
        for (const auto &lhs : signals) {
            for (const auto &other : signals) {
                // the right signal of the duration of the left one
                if (other.duration() < lhs.duration()) {
                    continue;
                }
                const FiniteSignal<V> rhs = other.cutoff(lhs.duration());
                for (const StlInterval &I : intervals) {
                    if (I.is_empty_object() || I.lower() < 0) {
                        continue;
                    }
                    for (std::size_t k = 1; k < values.size(); ++k) {
                        oracle::check(
                            wire<V>(lhs.until(I, rhs, values[0], values[k])),
                            aux_signal<V>("finiteSignal.until", {operand("lhs", wire<V>(lhs)),
                                                                 operand("I", lean::stl_json(I)),
                                                                 operand("rhs", wire<V>(rhs)),
                                                                 {"low", code<V>(values[0])},
                                                                 {"up", code<V>(values[k])}}));
                    }
                }
            }
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_queries<bool>();
    aux_queries<Kleene>();
    aux_logic<bool>();
    aux_logic<Kleene>();
    aux_intervals_ops<bool>();
    aux_intervals_ops<Kleene>();
    aux_until<bool>();
    aux_until<Kleene>();
    return test::finish("lean finite signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
