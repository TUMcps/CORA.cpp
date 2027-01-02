// test_interval_round - interval round: the bounds of an interval rounded to decimals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/round.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void round_to_integers(const std::string &b) {
    // halves go away from zero
    const Interval I(vec({-2.5, -0.4, 0.5, 1.49}), vec({-1.5, 0.5, 2.5, 1.51}));
    const Interval R = I.round();
    check(R.inf().data() == std::vector<double>({-3, 0, 1, 1}) &&
              R.sup().data() == std::vector<double>({-2, 1, 3, 2}),
          b + ": the bounds to the nearest integer, halves away from zero");
    check(I.round(0, "decimals").inf().data() == R.inf().data(), b + ": the default is 0 decimals");
    // a batch
    const Interval S = Interval::stack({I, I}).round();
    check(S.inf().shape() == std::vector<int64_t>({2, 4}), b + ": a batch has a batch shape");
    check(S.sup().slice(0, 1, 2).reshape({4}).data() == R.sup().data(), b + ": a batch member");
}

void round_to_decimals(const std::string &b) {
    const Interval I(vec({1.234, -1.236}), vec({2.347, -0.004}));
    const Interval R = I.round(2);
    check(close(R.inf(), std::vector<double>{1.23, -1.24}) &&
              close(R.sup(), std::vector<double>{2.35, 0.0}),
          b + ": two decimals");
}

void round_to_significant_digits(const std::string &b) {
    const Interval I(vec({-1234.5, 0.0, 0.0012345}), vec({-0.5, 0.0, 987654.0}));
    const Interval R = I.round(2, "significant");
    check(close(R.inf(), std::vector<double>{-1200, 0, 0.0012}, 1e-12) &&
              close(R.sup(), std::vector<double>{-0.5, 0, 990000}, 1e-9),
          b + ": two significant digits");
    const Interval unbounded(vec({-INFINITY}), vec({1.25}));
    check(unbounded.round(1, "significant").inf().item() == -INFINITY &&
              unbounded.round(1, "significant").sup().item() == 1.0,
          b + ": infinity stays");
}

/// A negative number of digits, an unknown type and no significant digit are refused; with the
/// checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({1.4}), vec({2.6}));
    check(test::raises([&] { I.round(-1); }, Error::wrong_value), "round: negative digits");
    check(test::raises([&] { I.round(1, "digits"); }, Error::wrong_value), "round: unknown type");
    check(test::raises([&] { I.round(0, "significant"); }, Error::wrong_value),
          "round: no significant digit");
    const std::vector<double> on = I.round().sup().data();
    ChecksScope off(false);
    check(I.round().sup().data() == on, "round: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        round_to_integers(b);
        round_to_decimals(b);
        round_to_significant_digits(b);
    });
    checks_and_their_switch();
    return test::finish("interval round");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
