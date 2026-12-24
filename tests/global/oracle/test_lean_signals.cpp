// test_lean_signals - the logic signals over [0, inf) against the CORALean oracle
//
// Bit for bit on the signals of every value, the signals that change at a point only, random
// signals and random intervals (empty, a point, touching ends, unbounded): the constructors, the
// logic at every time, the queries and the equality. The times are compared exactly, so no number
// is rounded and every backend gives the same answer. Kleene signals in the same way, with their
// conversions, the four-valued and the tentative Kleene signals. The until is in
// test_lean_signals_until.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/signals/fourValuedSignal.m:and_
// ORACLE: specification/signals/fourValuedSignal.m:at
// ORACLE: specification/signals/fourValuedSignal.m:combine
// ORACLE: specification/signals/fourValuedSignal.m:conclusiveInterval
// ORACLE: specification/signals/fourValuedSignal.m:eq
// ORACLE: specification/signals/fourValuedSignal.m:findIntervals
// ORACLE: specification/signals/fourValuedSignal.m:fourValuedSignal
// ORACLE: specification/signals/fourValuedSignal.m:fromKleeneSignal
// ORACLE: specification/signals/fourValuedSignal.m:indicator
// ORACLE: specification/signals/fourValuedSignal.m:merge
// ORACLE: specification/signals/fourValuedSignal.m:not
// ORACLE: specification/signals/fourValuedSignal.m:or_
// ORACLE: specification/signals/fourValuedSignal.m:set
// ORACLE: specification/signals/fourValuedSignal.m:toKleeneSignal
// ORACLE: specification/signals/fourValuedSignal.m:uniformSignal
// ORACLE: specification/signals/kleeneSignal.m:and_
// ORACLE: specification/signals/kleeneSignal.m:at
// ORACLE: specification/signals/kleeneSignal.m:combine
// ORACLE: specification/signals/kleeneSignal.m:eq
// ORACLE: specification/signals/kleeneSignal.m:findIntervals
// ORACLE: specification/signals/kleeneSignal.m:fromBoolSignal
// ORACLE: specification/signals/kleeneSignal.m:indicator
// ORACLE: specification/signals/kleeneSignal.m:kleeneSignal
// ORACLE: specification/signals/kleeneSignal.m:not
// ORACLE: specification/signals/kleeneSignal.m:or_
// ORACLE: specification/signals/kleeneSignal.m:set
// ORACLE: specification/signals/kleeneSignal.m:toBoolSignal
// ORACLE: specification/signals/tentativeKleeneSignal.m:emptySignal
// ORACLE: specification/signals/tentativeKleeneSignal.m:getInterval
// ORACLE: specification/signals/tentativeKleeneSignal.m:observe
// ORACLE: specification/signals/tentativeKleeneSignal.m:setInvalid
// ORACLE: specification/signals/tentativeKleeneSignal.m:tentativeKleeneSignal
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
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"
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
    for (int k = 0; k < 4; ++k) {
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
    for (int k = 0; k < 3; ++k) {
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

/// The conversions between Kleene and Boolean signals.
void aux_kleene() {
    // a Boolean signal as a Kleene one
    oracle::run("kleeneSignal.fromBoolSignal", [&](oracle::Random &) {
        for (const auto &b : aux_signals<bool>()) {
            oracle::check(
                wire<Kleene>(KleeneSignal::from_bool_signal(b)),
                ask("kleeneSignal.fromBoolSignal", {operand("sig", wire<bool>(b))}, "sig"));
        }
    });
    // back, unknown mapped to false or true, and without a map where nothing is unknown
    oracle::run("kleeneSignal.toBoolSignal", [&](oracle::Random &) {
        for (const auto &s : aux_signals<Kleene>()) {
            for (const bool map : {false, true}) {
                oracle::check(wire<bool>(s.to_bool_signal(map)),
                              ask("kleeneSignal.toBoolSignal",
                                  {operand("sig", wire<Kleene>(s)), {"mapUnknownTo", map}}, "sig"));
            }
            if (!s.any_true(StlInterval(0, sig_test::kInf), Kleene::unknown)) {
                oracle::check(
                    wire<bool>(s.to_bool_signal()),
                    ask("kleeneSignal.toBoolSignal", {operand("sig", wire<Kleene>(s))}, "sig"));
            }
        }
    });
}

/// The two members of a tentative Kleene signal as operands.
std::vector<lean::Operand> aux_tentative(const TentativeKleeneSignal &s) {
    return {operand("canBeTrue", wire<bool>(s.can_be_true())),
            operand("canBeFalse", wire<bool>(s.can_be_false()))};
}

/// The reply to `op` against both members of `mine`.
void aux_check_tentative(const TentativeKleeneSignal &mine, const char *op,
                         const std::vector<lean::Operand> &operands) {
    const lean::Reply r = lean::ask(op, operands);
    oracle::check(wire<bool>(mine.can_be_true()), r.get<cora::Json>("canBeTrue"));
    oracle::check(wire<bool>(mine.can_be_false()), r.get<cora::Json>("canBeFalse"));
}

/// The observations: none, one signal of each kind of value, and random pairs.
std::vector<TentativeKleeneSignal> aux_observations() {
    const std::vector<PointSegmentSignal<bool>> signals = aux_signals<bool>();
    std::vector<TentativeKleeneSignal> out{TentativeKleeneSignal::empty_signal()};
    for (std::size_t i = 0; i < signals.size(); i += 2) {
        out.emplace_back(signals[i], signals[(i * 7 + 3) % signals.size()]);
    }
    return out;
}

/// The construction, the observations, their removal and the four-valued reading.
void aux_tentative_signals() {
    const std::vector<TentativeKleeneSignal> signals = aux_observations();
    const std::vector<StlInterval> intervals = aux_intervals();
    // the constructor and the signal that has observed nothing
    oracle::run("tentativeKleeneSignal.tentativeKleeneSignal", [&](oracle::Random &) {
        for (const auto &s : signals) {
            aux_check_tentative(s, "tentativeKleeneSignal.tentativeKleeneSignal", aux_tentative(s));
        }
    });
    oracle::run("tentativeKleeneSignal.emptySignal", [](oracle::Random &) {
        aux_check_tentative(TentativeKleeneSignal::empty_signal(),
                            "tentativeKleeneSignal.emptySignal", {});
    });
    // an observation of each value, and the removal, on every interval
    oracle::run("tentativeKleeneSignal.observe", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const StlInterval &I : intervals) {
                for (const Kleene v : sig_test::all_values<Kleene>()) {
                    std::vector<lean::Operand> in = aux_tentative(s);
                    in.push_back(operand("I", lean::stl_json(I)));
                    in.push_back({"value", code<Kleene>(v)});
                    aux_check_tentative(s.observe(I, v), "tentativeKleeneSignal.observe", in);
                }
            }
        }
    });
    oracle::run("tentativeKleeneSignal.setInvalid", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const StlInterval &I : intervals) {
                std::vector<lean::Operand> in = aux_tentative(s);
                in.push_back(operand("I", lean::stl_json(I)));
                aux_check_tentative(s.set_invalid(I), "tentativeKleeneSignal.setInvalid", in);
            }
        }
    });
    // the observations on an interval and everywhere as a four-valued signal
    oracle::run("tentativeKleeneSignal.getInterval", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const StlInterval &I : intervals) {
                std::vector<lean::Operand> in = aux_tentative(s);
                in.push_back(operand("I", lean::stl_json(I)));
                oracle::check(wire<FourValued>(s.get_interval(I)),
                              ask("tentativeKleeneSignal.getInterval", in, "sig"));
            }
        }
    });
    oracle::run("tentativeKleeneSignal.toFourValued", [&](oracle::Random &) {
        for (const auto &s : signals) {
            oracle::check(wire<FourValued>(s.to_four_valued()),
                          ask("tentativeKleeneSignal.toFourValued", aux_tentative(s), "sig"));
        }
    });
}

/// The merge of observations, and how far a signal is conclusive.
void aux_observed(const std::vector<PointSegmentSignal<FourValued>> &signals) {
    // the merge of observations, and how far a signal is conclusive
    oracle::run("fourValuedSignal.merge", [&](oracle::Random &) {
        for (std::size_t i = 0; i < signals.size(); ++i) {
            const auto &a = signals[i], &b = signals[(i * 7 + 3) % signals.size()];
            oracle::check(wire<FourValued>(a.merge(b)), ask("fourValuedSignal.merge",
                                                            {operand("sig", wire<FourValued>(a)),
                                                             operand("other", wire<FourValued>(b))},
                                                            "sig"));
        }
    });
    oracle::run("fourValuedSignal.conclusiveInterval", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const StlInterval &I : aux_intervals()) {
                oracle::check(
                    lean::stl_json(s.conclusive_interval(I)),
                    ask("fourValuedSignal.conclusiveInterval",
                        {operand("sig", wire<FourValued>(s)), operand("ignore", lean::stl_json(I))},
                        "I"));
            }
        }
    });
}

/// The uniform signal, the conversions of the four-valued signals, merge and the conclusive
/// interval.
void aux_four_valued() {
    const std::vector<PointSegmentSignal<FourValued>> signals = aux_signals<FourValued>();
    // the constructors from a value and from a Kleene signal
    oracle::run("fourValuedSignal.uniformSignal", [](oracle::Random &) {
        for (const FourValued v : sig_test::all_values<FourValued>()) {
            oracle::check(
                wire<FourValued>(FourValuedSignal::uniform_signal(v)),
                ask("fourValuedSignal.uniformSignal", {{"val", code<FourValued>(v)}}, "sig"));
        }
    });
    oracle::run("fourValuedSignal.fromKleeneSignal", [](oracle::Random &) {
        for (const auto &k : aux_signals<Kleene>()) {
            oracle::check(
                wire<FourValued>(FourValuedSignal::from_kleene_signal(k)),
                ask("fourValuedSignal.fromKleeneSignal", {operand("sig", wire<Kleene>(k))}, "sig"));
        }
    });
    // back, inconclusive mapped to each value, and without a map where nothing is inconclusive
    oracle::run("fourValuedSignal.toKleeneSignal", [&](oracle::Random &) {
        for (const auto &s : signals) {
            for (const Kleene map : sig_test::all_values<Kleene>()) {
                oracle::check(wire<Kleene>(s.to_kleene_signal(map)),
                              ask("fourValuedSignal.toKleeneSignal",
                                  {operand("sig", wire<FourValued>(s)),
                                   {"mapInconclusiveTo", code<Kleene>(map)}},
                                  "sig"));
            }
            if (!s.any_true(StlInterval(0, sig_test::kInf), FourValued::inconclusive)) {
                oracle::check(wire<Kleene>(s.to_kleene_signal()),
                              ask("fourValuedSignal.toKleeneSignal",
                                  {operand("sig", wire<FourValued>(s))}, "sig"));
            }
        }
    });
    aux_observed(signals);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the Boolean signals and their queries
    aux_common<bool>({"pointSegmentSignal.pointSegmentSignal", "pointSegmentSignal.indicator",
                      "pointSegmentSignal.at", "pointSegmentSignal.set", "pointSegmentSignal.not",
                      "pointSegmentSignal.and", "pointSegmentSignal.or",
                      "pointSegmentSignal.combine", "pointSegmentSignal.findIntervals",
                      "pointSegmentSignal.isequal"});
    aux_boolean();
    // the Kleene signals, their conversions, and the tentative signals
    aux_common<Kleene>({"kleeneSignal.kleeneSignal", "kleeneSignal.indicator", "kleeneSignal.at",
                        "kleeneSignal.set", "kleeneSignal.not", "kleeneSignal.and",
                        "kleeneSignal.or", "kleeneSignal.combine", "kleeneSignal.findIntervals",
                        "kleeneSignal.isequal"});
    aux_kleene();
    aux_tentative_signals();
    // the four-valued signals
    aux_common<FourValued>({"fourValuedSignal.fourValuedSignal", "fourValuedSignal.indicator",
                            "fourValuedSignal.at", "fourValuedSignal.set", "fourValuedSignal.not",
                            "fourValuedSignal.and", "fourValuedSignal.or",
                            "fourValuedSignal.combine", "fourValuedSignal.findIntervals",
                            "fourValuedSignal.isequal"});
    aux_four_valued();
    return test::finish("lean signals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
