// test_lean_peak_ranges - the ranges of sine, cosine and integer powers against CORALean
//
// detail::trig_over_peaks and detail::power_by_squares, which the Taylor models and the activation
// boxes take, against taylm.rangeTrig and taylm.rangePow, which hold every value of the function
// on the range (Taylm.rangeTrig_mem, Taylm.rangePow_mem): intervals of one sign, across zero,
// across peaks, wider than a period and of one point; powers 0 to 7. The oracle has no -0, so
// both sides read it as 0. Negative powers and root_of_ends have no op here.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/peak_ranges

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "global/trig_peaks.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals (n, 1): random ones of widths up to 8, then fixed ones around zero and the peaks of
/// sine and cosine, more than a period and points.
tensor::Range aux_intervals(oracle::Random &rnd) {
    std::vector<double> l = (rnd.matrix(1, 24) * 8.0).data(),
                        w = (rnd.matrix(1, 24).abs() * 8.0).data(), u(24);
    for (std::size_t i = 0; i < 24; ++i) {
        u[i] = l[i] + (i % 2 == 0 ? w[i] : w[i] / 16);
    }
    // the fixed intervals after the random ones
    for (const auto &[a, b] : std::vector<std::pair<double, double>>{{-1.0, 2.0},
                                                                     {-2.0, 1.0},
                                                                     {0.0, 1.0},
                                                                     {-1.0, 0.0},
                                                                     {1.5, 1.7},
                                                                     {4.6, 4.8},
                                                                     {3.0, 3.3},
                                                                     {-0.2, 0.3},
                                                                     {-1.7, -1.5},
                                                                     {-9.0, 0.5},
                                                                     {2.0, 9.0},
                                                                     {0.7, 0.7},
                                                                     {-3.0, -3.0}}) {
        l.push_back(a);
        u.push_back(b);
    }
    const int64_t n = int64_t(l.size());
    return {Tensor::from_data(l, {n, 1}), Tensor::from_data(u, {n, 1})};
}

/// The range r against the reply "R" of the oracle's op.
void aux_check(const std::string &what, const tensor::Range &r, const std::string &op,
               const std::vector<lean::Operand> &request) {
    const auto [lo, hi] = lean::ask(op.c_str(), request).get<lean::Interval>("R").gather();
    oracle::check(what + " inf", r.lo + 0.0, lo + 0.0);
    oracle::check(what + " sup", r.hi + 0.0, hi + 0.0);
}

void aux_check_trig(oracle::Random &rnd) {
    for (int trial = 0; trial < 20; ++trial) {
        const tensor::Range a = aux_intervals(rnd);
        // the range of the sine or the cosine
        for (const bool cosine : {false, true}) {
            aux_check(cosine ? "cos" : "sin", cora::detail::trig_over_peaks(a, cosine),
                      "taylm.rangeTrig",
                      {{"I", lean::Interval(lean::Tensor(a.lo), lean::Tensor(a.hi))},
                       {"cosine", cosine},
                       {"p", 24}});
        }
    }
}

void aux_check_powers(oracle::Random &rnd) {
    for (int trial = 0; trial < 5; ++trial) {
        const tensor::Range a = aux_intervals(rnd);
        // the range of each power
        for (int n = 0; n <= 7; ++n) {
            aux_check("power " + std::to_string(n), cora::detail::power_by_squares(a, n),
                      "taylm.rangePow",
                      {{"I", lean::Interval(lean::Tensor(a.lo), lean::Tensor(a.hi))}, {"j", n}});
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("taylm.rangeTrig", aux_check_trig);
    oracle::run("taylm.rangePow", aux_check_powers);
    return test::finish("lean peak ranges");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
