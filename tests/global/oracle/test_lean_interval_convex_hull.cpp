// test_lean_interval_convex_hull - Interval::convex_hull against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/convHull_.m
// ORACLE: contSet/@contSet/convHull.m
// ORACLE: contSet/@contSet/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
    test::oracle::run("interval.convHull", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            test::oracle::check(I.convex_hull(J), lean::Interval(I).convex_hull(lean::Interval(J)));
        }
    });
    // an empty first operand: the second (CORALean's hull of its empty box [1, 0] is wider)
    test::oracle::run("interval.convHull", [](test::oracle::Random &rnd) {
        const Interval J = rnd.box(3), X = Interval::empty(3).convex_hull(J);
        test::check(X.inf().data() == J.inf().data() && X.sup().data() == J.sup().data(),
                    "convHull: the empty set adds nothing");
    });
    return test::finish("lean interval convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
