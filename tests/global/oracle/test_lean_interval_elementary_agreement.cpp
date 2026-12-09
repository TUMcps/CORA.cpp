// test_lean_interval_elementary_agreement - sign, sin and sinh against the CORALean oracle, as
//
// agreement within a bound
//
// CORA evaluates sin and sinh with the platform math library, and CORALean's float definitions are
// tuned enclosures (a midpoint form for sin, exp-based halvings for sinh), so no bit-exact test
// exists. CORA.cpp's bounds differ from the oracle's by at most kAgree, relative, for sin on
// intervals inside [-1.2, 1.2], where the cosine is certified positive and the oracle takes the
// corner values (measured 3e-15 at p = 20); for sinh by at most kLooseAgree (measured 1.3e-5 on
// [-3, 3]). For sign, CORA's lower bound is 1 on a positive interval where the oracle's is 0 (a
// float comparison certifies only <=): the intervals agree bit for bit across 0, which is what is
// compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kAgree = 1e-12, kLooseAgree = 1e-3;
constexpr int kTerms = 20;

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
    const std::pair<Tensor, Tensor> theirs = b.gather();
    const std::vector<double> mine_lo = a.inf().data(), mine_hi = a.sup().data();
    const std::vector<double> lo = theirs.first.data(), hi = theirs.second.data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        for (const auto &[x, y] : {std::pair{mine_lo[i], lo[i]}, {mine_hi[i], hi[i]}}) {
            if (std::abs(x - y) > agree * std::max(1.0, std::abs(y))) {
                std::cerr << "  " << what << ": " << x << " in CORA.cpp, " << y
                          << " in the oracle\n";
                ok = false;
            }
        }
    }
    return ok;
}

/// One function on intervals drawn from [low, high]: within `agree` of the oracle's bounds.
template <class F, class G>
void aux_function(const std::string &name, double agree, double low, double high, F mine,
                  G theirs) {
    test::oracle::run("interval." + name, [&](test::oracle::Random &rnd) {
        for (const int n : {1, 4}) {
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
        "sin", kAgree, -1.2, 1.2, [](const Interval &I) { return I.sin(); },
        [](const lean::Interval &I) { return I.sin(kTerms); });
    aux_function(
        "sinh", kLooseAgree, -3, 3, [](const Interval &I) { return I.sinh(); },
        [](const lean::Interval &I) { return I.sinh(kTerms); });
    // across 0 the oracle's bounds are -1 and 1 as CORA's
    test::oracle::run("interval.sign", [](test::oracle::Random &rnd) {
        for (const int n : {1, 4}) {
            const Interval I = aux_box(rnd, n, -2, 2);
            const Interval across(I.inf().abs().negative() - 0.5, I.sup().abs() + 0.5);
            test::oracle::check("sign across 0", across.sign(), lean::Interval(across).sign());
        }
    });
    return test::finish("lean interval elementary agreement");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
