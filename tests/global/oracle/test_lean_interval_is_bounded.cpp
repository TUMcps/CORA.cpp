// test_lean_interval_is_bounded - Interval::is_bounded against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"
#include <limits>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.isBounded", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.is_bounded(), lean::Interval(I).is_bounded());
        }
    });
    // a batch with an empty member: each member as the oracle answers it alone
    test::oracle::run("interval.isBounded", [](test::oracle::Random &rnd) {
        const Interval I = rnd.box(3), none = Interval::empty(3);
        const Tensor got = Interval::stack({I, none}).is_bounded().tensor();
        // the sum with R^3 leaves the empty member empty, on infinite bounds
        const Tensor wide =
            Interval::stack({I, none}).plus(Interval::unbounded(3)).is_bounded().tensor();
        test::check(wide.data()[0] == 0 &&
                        (wide.data()[1] != 0) == lean::Interval(none).is_bounded(),
                    "isBounded: an empty member on infinite bounds");
        test::check((got.data()[0] != 0) == lean::Interval(I).is_bounded(), "isBounded: a box");
        test::check((got.data()[1] != 0) == lean::Interval(none).is_bounded(), "isBounded: empty");
    });
    // one infinite bound each (no lean values): the answers follow from the definition
    const double kInf = std::numeric_limits<double>::infinity();
    test::check(!Interval(Tensor({-kInf, 0.0}), Tensor({1.0, 1.0})).is_bounded().all(),
                "isBounded: an infinite lower bound");
    test::check(!Interval(Tensor({0.0, 0.0}), Tensor({1.0, kInf})).is_bounded().all(),
                "isBounded: an infinite upper bound");
    return test::finish("lean interval is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
