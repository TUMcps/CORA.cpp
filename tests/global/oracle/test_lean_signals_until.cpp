// test_lean_signals_until - the until of the Boolean signals against the CORALean oracle
//
// Bit for bit at nearest, where the oracle runs CORA.cpp's order (untilFloat with the rounded
// difference of intervals): random signals and intervals with times on the halves, and with the
// times scaled by 0.1, which are rounded. No theorem covers the rounded difference, so the rows
// this test tags are not certified.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/signals/@pointSegmentSignal/until.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/stl.h"
#include "cora/global/rng.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::ask;
using signal_oracle::operand;
using signal_oracle::wire;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The signal with every time point multiplied by f.
PointSegmentSignal<bool> aux_scaled(const PointSegmentSignal<bool> &s, double f) {
    std::vector<double> t = s.time_points();
    for (double &x : t) {
        x *= f;
    }
    return {t, s.values()};
}

/// The interval with both bounds multiplied by f (not empty).
StlInterval aux_scaled(const StlInterval &I, double f) {
    return {I.lower() * f, I.upper() * f, I.left_closed(), I.right_closed()};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("pointSegmentSignal.until", [](oracle::Random &) {
        Rng rng(3);
        for (int trial = 0; trial < 120; ++trial) {
            const double f = trial % 2 == 0 ? 1.0 : 0.1;
            const auto lhs = aux_scaled(sig_test::random_signal<bool>(rng), f);
            const auto rhs = aux_scaled(sig_test::random_signal<bool>(rng), f);
            const StlInterval I = aux_scaled(sig_test::random_interval(rng), f);
            oracle::check(wire<bool>(lhs.until(I, rhs)),
                          ask("pointSegmentSignal.until",
                              {operand("lhs", wire<bool>(lhs)), operand("I", lean::stl_json(I)),
                               operand("rhs", wire<bool>(rhs))},
                              "sig"));
        }
    });
    return test::finish("lean signals until");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
