// test_lean_interval_times - Interval::times against the CORALean oracle (its `times`)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/times.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <vector>
#include <limits>
#include <cmath>
#include "cora/global/oracle/interval.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.times", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            test::oracle::check(I.times(J), lean::Interval(I).times(lean::Interval(J)));
        }
    });
    // the empty set as second factor: CORA.cpp keeps it empty (CORALean's times of its empty box
    // is a box of corner products, a superset)
    test::oracle::run("interval.times", [](test::oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        test::check(I.times(Interval::empty(3)).is_empty(), "times: the empty set");
    });
    // infinite and NaN bounds are no lean values: 0 * Inf is 0, a NaN bound stays NaN
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval zero = Interval(Tensor({0.0}), Tensor({0.0}))
                              .times(Interval(Tensor({-kInf}), Tensor({kInf})));
    test::check(zero.inf().data() == std::vector<double>{0.0} &&
                    zero.sup().data() == std::vector<double>{0.0},
                "times: 0 * Inf");
    const Interval bad = Interval(Tensor({std::numeric_limits<double>::quiet_NaN()}), Tensor({1.0}))
                             .times(Interval(Tensor({1.0}), Tensor({2.0})));
    test::check(std::isnan(bad.inf().data()[0]) && std::isnan(bad.sup().data()[0]),
                "times: a NaN bound");
    // a factor of numbers, of both signs
    test::oracle::run("interval.times", [](test::oracle::Random &rnd) {
        const Interval I = rnd.box(4);
        const Tensor v({-2.0, -0.5, 0.25, 3.0});
        test::oracle::check(I.times(v), lean::Interval(I).times(lean::Interval(Interval(v, v))));
    });
    return test::finish("lean interval times");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
