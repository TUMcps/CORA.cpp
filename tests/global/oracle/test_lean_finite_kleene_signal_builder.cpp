// test_lean_finite_kleene_signal_builder - FiniteKleeneSignalBuilder against the CORALean oracle
//
// The builder of several durations (0 too), then random sequences of intervals set as possibly true
// and possibly false: inside the duration, touching its ends, past it, unbounded. After every step
// both signals and the Kleene signal are compared exactly. An empty and a one-point interval, and a
// negative duration, are refused on both sides.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/finiteKleeneSignalBuilder.m:finiteKleeneSignalBuilder
// ORACLE: specification/finiteKleeneSignalBuilder.m:setPossiblyTrue
// ORACLE: specification/finiteKleeneSignalBuilder.m:setPossiblyFalse
// ORACLE: specification/finiteKleeneSignalBuilder.m:kleeneSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/rng.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <exception>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::operand;
using signal_oracle::wire;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two signals of the builder as the oracle takes them.
std::vector<lean::Operand> aux_operands(const FiniteKleeneSignalBuilder &b) {
    return {operand("possiblyTrue", wire<bool>(b.possibly_true_signal())),
            operand("possiblyFalse", wire<bool>(b.possibly_false_signal()))};
}

/// The builder against a reply of the oracle.
void aux_check(const FiniteKleeneSignalBuilder &b, const lean::Reply &r) {
    oracle::check(wire<bool>(b.possibly_true_signal()), r.get<Json>("possiblyTrue"));
    oracle::check(wire<bool>(b.possibly_false_signal()), r.get<Json>("possiblyFalse"));
}

/// Sets I on the builder and compares: the changed builder, or the refusal on both sides.
void aux_set(FiniteKleeneSignalBuilder &b, const StlInterval &I, bool possibly_true) {
    std::vector<lean::Operand> operands = aux_operands(b);
    operands.push_back(operand("I", lean::stl_json(I)));
    const char *op = possibly_true ? "finiteKleeneSignalBuilder.setPossiblyTrue"
                                   : "finiteKleeneSignalBuilder.setPossiblyFalse";
    // a set without more than one point is refused
    bool refused = false;
    try {
        possibly_true ? b.set_possibly_true(I) : b.set_possibly_false(I);
    } catch (const std::exception &) {
        refused = true;
    }
    try {
        const lean::Reply r = lean::ask(op, operands);
        test::check(!refused, std::string(op) + ": only we refuse");
        aux_check(b, r);
    } catch (const std::exception &) {
        test::check(refused, std::string(op) + ": only the oracle refuses");
    }
}

/// The Kleene signal of the builder.
void aux_kleene(const FiniteKleeneSignalBuilder &b) {
    oracle::check(
        wire<Kleene>(b.kleene_signal()),
        signal_oracle::ask("finiteKleeneSignalBuilder.kleeneSignal", aux_operands(b), "sig"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("finiteKleeneSignalBuilder.setPossiblyFalse")) {
        return 0;
    }
    oracle::run("finiteKleeneSignalBuilder.finiteKleeneSignalBuilder", [](oracle::Random &) {
        const char *op = "finiteKleeneSignalBuilder.finiteKleeneSignalBuilder";
        for (const double dur : {0.0, 0.1, 1.0, 7.5}) {
            aux_check(FiniteKleeneSignalBuilder(dur), lean::ask(op, {{"dur", dur}}));
        }
        // a negative duration
        test::check(test::throws([] { FiniteKleeneSignalBuilder(-1.0); }), "a negative duration");
        test::check(test::throws([op] { lean::ask(op, {{"dur", -1.0}}); }), "the oracle's refusal");
    });
    // each interval alone on a new builder, set as either
    oracle::run("finiteKleeneSignalBuilder.setPossiblyTrue", [](oracle::Random &) {
        const std::vector<StlInterval> intervals{StlInterval(),
                                                 StlInterval(1.0),
                                                 StlInterval(0, 1),
                                                 StlInterval(0, 4),
                                                 StlInterval(1, 2.5),
                                                 StlInterval(3, 9),
                                                 StlInterval(4, 5),
                                                 StlInterval(6, 8),
                                                 StlInterval(0, sig_test::kInf),
                                                 StlInterval(2, sig_test::kInf),
                                                 StlInterval(4, sig_test::kInf),
                                                 StlInterval(6, sig_test::kInf),
                                                 StlInterval(1, 2, false, false)};
        for (const double dur : {4.0, 0.0}) {
            for (const StlInterval &I : intervals) {
                for (const bool possibly_true : {true, false}) {
                    FiniteKleeneSignalBuilder b(dur);
                    aux_set(b, I, possibly_true);
                    aux_kleene(b);
                }
            }
        }
    });
    // random sequences: every value of the Kleene signal, runs that join and that split
    oracle::run("finiteKleeneSignalBuilder.kleeneSignal", [](oracle::Random &) {
        Rng rng(17);
        for (int trial = 0; trial < 20; ++trial) {
            FiniteKleeneSignalBuilder b(trial % 5 == 0 ? 0.7 : 5.0);
            for (int step = 0; step < 6; ++step) {
                aux_set(b, sig_test::random_interval(rng), step % 2 == 0);
                aux_kleene(b);
            }
        }
    });
    return test::finish("lean finite Kleene signal builder");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
