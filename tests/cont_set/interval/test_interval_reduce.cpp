// test_interval_reduce - interval reduce: the order reduction of an interval leaves it unchanged

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void reduce_returns_the_box(const std::string &b) {
    const Interval I(vec({-1.0, 0.5}), vec({2.0, 3.0}));
    for (const int order : {1, 3}) {
        const Interval R = I.reduce(order);
        check(R.inf().data() == I.inf().data() && R.sup().data() == I.sup().data(),
              b + ": the interval, order " + std::to_string(order));
    }
    check(I.reduce().sup().data() == I.sup().data(), b + ": the default order");
    const Interval S = Interval::stack({I, I}).reduce(2);
    check(S.inf().shape() == std::vector<int64_t>({2, 2}), b + ": a batch stays a batch");
}

/// An order below 1 is refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({-1.0}), vec({2.0}));
    check(test::raises([&] { I.reduce(0); }, Error::wrong_value), "reduce: order 0");
    ChecksScope off(false);
    check(I.reduce(2).sup().data() == I.sup().data(), "reduce: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(reduce_returns_the_box);
    checks_and_their_switch();
    return test::finish("interval reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
