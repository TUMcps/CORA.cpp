// test_lean_signals - the logic signals over [0, inf) against the CORALean oracle
//
// Bit for bit on the signals of every value, the signals that change at a point only, random
// signals and random intervals (empty, a point, touching ends, unbounded): the constructors, the
// logic at every time, the queries and the equality. The times are compared exactly, so no number
// is rounded and every backend gives the same answer. The until is in test_lean_signals_until.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/signals/@pointSegmentSignal/allTrue.m
// ORACLE: specification/signals/@pointSegmentSignal/anyTrue.m
// ORACLE: specification/signals/@pointSegmentSignal/combine.m
// ORACLE: specification/signals/@pointSegmentSignal/cutAtFirstFallingEdge.m
// ORACLE: specification/signals/@pointSegmentSignal/findIntervals.m
// ORACLE: specification/signals/@pointSegmentSignal/findLast.m
// ORACLE: specification/signals/@pointSegmentSignal/indicator.m
// ORACLE: specification/signals/@pointSegmentSignal/pointSegmentSignal.m
// ORACLE: specification/signals/@pointSegmentSignal/set.m
// ORACLE: specification/signals/logicSignal.m:and
// ORACLE: specification/signals/logicSignal.m:or

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/rng.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::ask;
using signal_oracle::code;
using signal_oracle::operand;
using signal_oracle::wire;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's names of the operations that the signals of every value type have.
struct Names {
    const char *make, *indicator, *at, *set, *not_, *and_, *or_, *combine, *find, *eq;
};

/// The signals to test: each value everywhere, a change at 0 only, and random ones.
template <TruthValue V>
std::vector<PointSegmentSignal<V>> aux_signals() {
    std::vector<PointSegmentSignal<V>> out;
    const std::vector<V> values = sig_test::all_values<V>();
    for (const V a : values) {
        out.push_back(PointSegmentSignal<V>::uniform_signal(a));
        for (const V b : values) {
            if (a != b) {
                out.push_back(PointSegmentSignal<V>({0.0}, {a, b}));
                out.push_back(PointSegmentSignal<V>({0.0, 1.0}, {a, a, b, a}));
            }
        }
    }
    Rng rng(7);
    for (int k = 0; k < 40; ++k) {
        out.push_back(sig_test::random_signal<V>(rng));
    }
    return out;
}

/// The intervals to test: empty, points, half-lines, touching ends, and random ones.
std::vector<StlInterval> aux_intervals() {
    std::vector<StlInterval> out{StlInterval(),
                                 StlInterval(0.0),
                                 StlInterval(1.5),
                                 StlInterval(0, sig_test::kInf),
                                 StlInterval(0, sig_test::kInf, false, false),
                                 StlInterval(1, 2, true, false),
                                 StlInterval(2, 3, false, true),
                                 StlInterval(0, 1, false, false),
                                 StlInterval(1, sig_test::kInf, false, false)};
    Rng rng(11);
    for (int k = 0; k < 20; ++k) {
        out.push_back(sig_test::random_interval(rng));
    }
    return out;
}

/// The logical operations of the oracle's `combine` on a list of values.
template <TruthValue V>
V aux_combine(const std::string &operation, const std::vector<V> &v) {
    V c = v[0];
    for (std::size_t k = 1; k < v.size(); ++k) {
        if constexpr (std::same_as<V, bool>) {
            c = operation == "and" ? c && v[k] : operation == "or" ? c || v[k] : c != v[k];
        } else {
            c = operation == "and" ? and_(c, v[k]) : or_(c, v[k]);
        }
    }
    if (operation == "not") {
        if constexpr (std::same_as<V, bool>) {
            return !v[0];
        } else {
            return not_(v[0]);
        }
    }
    return c;
}

/// The constructors, the value at a time and the signal set on an interval, for one value type.
template <TruthValue V>
void aux_values(const Names &names) {
    const std::vector<PointSegmentSignal<V>> signals = aux_signals<V>();
    const std::vector<StlInterval> intervals = aux_intervals();
    const std::vector<V> values = sig_test::all_values<V>();
    // the constructor, then indicator on every interval and pair of values
    oracle::run(names.make, [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<V>(s),
                          ask(names.make,
                              {operand("timePoints", signal_oracle::wire_times(s.time_points())),
                               operand("values", wire<V>(s.values()))},
                              "sig"));
        }
    });
    oracle::run(names.indicator, [&](oracle::Random &) {
        for (const StlInterval &I : intervals) {
            for (const V a : values) {
                for (const V d : values) {
                    oracle::check(wire<V>(PointSegmentSignal<V>::indicator(I, a, d)),
                                  ask(names.indicator,
                                      {operand("I", lean::stl_json(I)),
                                       {"val", code<V>(a)},
                                       {"default", code<V>(d)}},
                                      "sig"));
                }
            }
        }
    });
    // the value at time points and between them
    oracle::run(names.at, [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const double t : {0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 100.0}) {
                oracle::check(code<V>(s.at(t)),
                              lean::ask(names.at, {operand("sig", wire<V>(s)), {"t", t}})
                                  .template get<int64_t>("value"));
            }
        }
    });
    // the signal set to a value on each interval
    oracle::run(names.set, [&](oracle::Random &) {
        for (std::size_t i = 0; i < signals.size(); ++i) {
            const auto &s = signals[i];
            for (const StlInterval &I : intervals) {
                const V a = values[i % values.size()];
                oracle::check(wire<V>(s.set(I, a)), ask(names.set,
                                                        {operand("sig", wire<V>(s)),
                                                         operand("I", lean::stl_json(I)),
                                                         {"value", code<V>(a)}},
                                                        "sig"));
            }
        }
    });
}

/// The negation, the conjunction, the disjunction and combine at every time, for one value type.
template <TruthValue V>
void aux_logic(const Names &names) {
    const std::vector<PointSegmentSignal<V>> signals = aux_signals<V>();
    // the negation of every signal
    oracle::run(names.not_, [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<V>(s.not_()), ask(names.not_, {operand("sig", wire<V>(s))}, "sig"));
        }
    });
    // lists of one, two and three signals for the conjunction, disjunction and combine
    const auto lists = [&] {
        std::vector<std::vector<PointSegmentSignal<V>>> out;
        for (std::size_t i = 0; i + 2 < signals.size(); ++i) {
            out.push_back({signals[i], signals[i + 1], signals[i + 2]});
            out.push_back({signals[signals.size() - 1 - i], signals[i]});
        }
        out.push_back({signals.front()});
        return out;
    }();
    const auto list_operand = [](const std::vector<PointSegmentSignal<V>> &l) {
        cora::Json j = cora::Json::array();
        for (const auto &s : l) {
            j.push(wire<V>(s));
        }
        return operand("sigs", std::move(j));
    };
    // the conjunction and the disjunction of each list
    for (const char *op : {names.and_, names.or_}) {
        oracle::run(op, [&](oracle::Random &) {
            for (const auto &l : lists) {
                const auto mine = op == names.and_ ? PointSegmentSignal<V>::and_(l)
                                                   : PointSegmentSignal<V>::or_(l);
                oracle::check(wire<V>(mine), ask(op, {list_operand(l)}, "sig"));
            }
        });
    }
    // combine with every operation of the oracle
    oracle::run(names.combine, [&](oracle::Random &) {
        std::vector<std::string> operations{"and", "or", "not"};
        if constexpr (std::same_as<V, bool>) {
            operations.emplace_back("xor");
        }
        for (const std::string &operation : operations) {
            for (const auto &l : lists) {
                const auto mine = PointSegmentSignal<V>::combine(
                    [&](const std::vector<V> &v) { return aux_combine<V>(operation, v); }, l);
                oracle::check(
                    wire<V>(mine),
                    ask(names.combine, {{"operation", operation}, list_operand(l)}, "sig"));
            }
        }
    });
}

/// The runs of each value and the equality, for one value type.
template <TruthValue V>
void aux_runs(const Names &names) {
    const std::vector<PointSegmentSignal<V>> signals = aux_signals<V>();
    const std::vector<V> values = sig_test::all_values<V>();
    // the maximal intervals of each value, then the equality of equal and different signals
    oracle::run(names.find, [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const V match : values) {
                oracle::check(wire(s.find_intervals(match)),
                              ask(names.find,
                                  {operand("sig", wire<V>(s)), {"match", code<V>(match)}},
                                  "intervals"));
            }
        }
    });
    oracle::run(names.eq, [&](oracle::Random &) {
        for (std::size_t i = 0; i < signals.size(); ++i) {
            for (const std::size_t j : {i, (i + 1) % signals.size(), (i * 7) % signals.size()}) {
                oracle::check(signals[i].isequal(signals[j], 0.0),
                              lean::ask(names.eq, {operand("sig", wire<V>(signals[i])),
                                                   operand("other", wire<V>(signals[j])),
                                                   {"tol", lean::number(0.0)}})
                                  .template get<bool>("value"));
            }
        }
    });
}

/// Every operation that the signals of all value types have.
template <TruthValue V>
void aux_common(const Names &names) {
    aux_values<V>(names);
    aux_logic<V>(names);
    aux_runs<V>(names);
}

/// The queries of a Boolean signal: the last time, all and some on an interval, the cut.
void aux_boolean() {
    const std::vector<PointSegmentSignal<bool>> signals = aux_signals<bool>();
    const std::vector<StlInterval> intervals = aux_intervals();
    oracle::run("pointSegmentSignal.findLast", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const bool match : {false, true}) {
                const StlEndpoint mine = s.find_last(match);
                const lean::Reply r = lean::ask("pointSegmentSignal.findLast",
                                                {operand("sig", wire<bool>(s)), {"match", match}});
                oracle::check(mine.closed, r.get<bool>("closed"));
                oracle::check(std::isinf(mine.value) ? cora::Json("inf")
                                                     : cora::Json(lean::Tensor::encode(mine.value)),
                              r.get<cora::Json>("time"));
            }
        }
    });
    // whether all or some values on an interval are match
    for (const char *op : {"pointSegmentSignal.allTrue", "pointSegmentSignal.anyTrue"}) {
        const bool all = std::string(op) == "pointSegmentSignal.allTrue";
        oracle::run(op, [&](oracle::Random &) {
            for (const auto &s : signals) {
                for (const StlInterval &I : intervals) {
                    for (const bool match : {false, true}) {
                        const bool mine = all ? s.all_true(I, match) : s.any_true(I, match);
                        oracle::check(mine, lean::ask(op, {operand("sig", wire<bool>(s)),
                                                           operand("I", lean::stl_json(I)),
                                                           {"match", match}})
                                                .get<bool>("value"));
                    }
                }
                // the default interval [0, inf) and value
                oracle::check(all ? s.all_true() : s.any_true(),
                              lean::ask(op, {operand("sig", wire<bool>(s))}).get<bool>("value"));
            }
        });
    }
    // the cut at the first falling edge
    oracle::run("pointSegmentSignal.cutAtFirstFallingEdge", [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<bool>(s.cut_at_first_falling_edge()),
                          ask("pointSegmentSignal.cutAtFirstFallingEdge",
                              {operand("sig", wire<bool>(s))}, "sig"));
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_common<bool>({"pointSegmentSignal.pointSegmentSignal", "pointSegmentSignal.indicator",
                      "pointSegmentSignal.at", "pointSegmentSignal.set", "pointSegmentSignal.not",
                      "pointSegmentSignal.and", "pointSegmentSignal.or",
                      "pointSegmentSignal.combine", "pointSegmentSignal.findIntervals",
                      "pointSegmentSignal.isequal"});
    aux_boolean();
    return test::finish("lean signals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
