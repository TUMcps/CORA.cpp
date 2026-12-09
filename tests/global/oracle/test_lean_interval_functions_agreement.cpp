// test_lean_interval_functions_agreement - the elementary functions of Interval against the
//
// CORALean oracle, as agreement within a bound
//
// exp, log, cosh, acos, atan2, sqrt, tan and tanh. The oracle's floats are a tuned enclosure
// (bisection with k steps, series with p terms), not libm, so no bit-exact test exists. For acos
// and atan2 CORA.cpp's bounds (libm, as CORA) differ from the oracle's by at most kAgree, relative,
// at p = 20, k = 24 (measured: 1e-6). exp, log and cosh differ by at most kLooseAgree (measured:
// 3e-5 for exp, 1e-5 for log on [1, 40]; the oracle is looser than libm), tanh too (3e-7). sqrt and
// tan are taken on intervals where the oracle's principal branch and CORA agree (inf >= 0, inside
// (-1.4, 1.4)): they differ by at most kSqrtAgree and kTanAgree (measured: 2e-16, 2e-14).

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kAgree = 1e-6, kLooseAgree = 1e-3, kSqrtAgree = 1e-15, kTanAgree = 1e-13;
constexpr int kTerms = 20, kSteps = 24;

/// An interval of n dimensions with bounds drawn from [low, high].
Interval aux_box(test::oracle::Random &rnd, int n, double low, double high) {
    std::vector<double> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        a[i] = rnd.uniform(low, high);
        b[i] = rnd.uniform(low, high);
        if (a[i] > b[i]) {
            std::swap(a[i], b[i]);
        }
    }
    return {test::vec(a), test::vec(b)};
}

/// Whether the bounds of a and b differ by at most `agree`, relatively.
bool aux_agree(const std::string &what, const Interval &a, const lean::Interval &b, double agree) {
    bool ok = true;
    const std::pair<std::vector<double>, std::vector<double>> mine{a.inf().data(), a.sup().data()};
    const std::pair<Tensor, Tensor> theirs = b.gather();
    const std::vector<double> lo = theirs.first.data(), hi = theirs.second.data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        for (const auto &[x, y] : {std::pair{mine.first[i], lo[i]}, {mine.second[i], hi[i]}}) {
            if (std::abs(x - y) > agree * std::max(1.0, std::abs(y))) {
                std::cerr << "  " << what << ": " << x << " in CORA.cpp, " << y
                          << " in the oracle\n";
                ok = false;
            }
        }
    }
    return ok;
}

/// One function: CORA.cpp's result on intervals drawn from [low, high] against the oracle's, in
/// agreement within `agree` (relative).
void aux_function(const std::string &name, double agree, double low, double high,
                  const std::function<Interval(const Interval &)> &mine,
                  const std::function<lean::Interval(const lean::Interval &)> &theirs) {
    test::oracle::run("interval." + name, [&](test::oracle::Random &rnd) {
        for (const int n : {1}) {
            const Interval I = aux_box(rnd, n, low, high);
            const Interval R = mine(I);
            const lean::Interval O = theirs(lean::Interval(I));
            test::check(aux_agree(name, R, O, agree), name + ": within the agreement bound");
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    aux_function(
        "exp", kLooseAgree, -5, 5, [](const Interval &I) { return I.exp(); },
        [](const lean::Interval &I) { return I.exp(kTerms); });
    // the oracle's log needs 1 <= inf <= 2^p / 2
    aux_function(
        "log", kLooseAgree, 1, 40, [](const Interval &I) { return I.log(); },
        [](const lean::Interval &I) { return I.log(kTerms, kSteps); });
    aux_function(
        "cosh", kLooseAgree, -3, 3, [](const Interval &I) { return I.cosh(); },
        [](const lean::Interval &I) { return I.cosh(kTerms); });
    aux_function(
        "acos", kAgree, -1, 1, [](const Interval &I) { return I.acos(); },
        [](const lean::Interval &I) { return I.acos(kTerms, kSteps); });
    // atan2 off the branch cut (x > 0), where the corner hull is an enclosure
    aux_function(
        "atan2", kAgree, 0.5, 4, [](const Interval &I) { return I.atan2(I.plus(I)); },
        [](const lean::Interval &I) { return I.atan2(I.plus(I), kTerms, kSteps); });
    aux_function(
        "sqrt", kSqrtAgree, 0, 40, [](const Interval &I) { return I.sqrt(); },
        [](const lean::Interval &I) { return I.sqrt(kTerms); });
    aux_function(
        "tan", kTanAgree, -1.4, 1.4, [](const Interval &I) { return I.tan(); },
        [](const lean::Interval &I) { return I.tan(kTerms); });
    aux_function(
        "tanh", kLooseAgree, -3, 3, [](const Interval &I) { return I.tanh(); },
        [](const lean::Interval &I) { return I.tanh(kTerms); });
    return test::finish("lean interval functions agreement");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
