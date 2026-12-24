// test_lean_interval_is_intersecting - Interval::is_intersecting against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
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
    test::oracle::run("interval.isIntersecting", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n), K = I.enlarge(0.5);
            test::oracle::check(I.is_intersecting(J, 0.0),
                                lean::Interval(I).is_intersecting(lean::Interval(J), 0.0));
            test::oracle::check(I.is_intersecting(K, 0.0),
                                lean::Interval(I).is_intersecting(lean::Interval(K), 0.0));
            test::oracle::check(I.is_intersecting(I, 0.0),
                                lean::Interval(I).is_intersecting(lean::Interval(I), 0.0));
        }
    });
    // apart by 2^-40, wholly below the first, and starting below but reaching in
    test::oracle::run("interval.isIntersecting", [](test::oracle::Random &) {
        const Interval I(Tensor({2.0, 0.0}), Tensor({3.0, 1.0}));
        const Interval near(Tensor({3.0 + 0x1p-40, 0.0}), Tensor({4.0, 1.0}));
        const Interval below(Tensor({0.0, 0.0}), Tensor({1.0, 1.0}));
        const Interval reach(Tensor({0.0, 0.0}), Tensor({2.5, 1.0}));
        for (const Interval &J : {near, below, reach}) {
            test::oracle::check(I.is_intersecting(J, 0.0),
                                lean::Interval(I).is_intersecting(lean::Interval(J), 0.0));
        }
    });
    return test::finish("lean interval is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
