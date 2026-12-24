// test_lean_interval_unite - Interval::unite against the CORALean oracle (its `or`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/or.m
// ORACLE: contSet/@contSet/or.m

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
    test::oracle::run("interval.or", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            test::oracle::check(I.unite(J), lean::Interval(I).unite(lean::Interval(J)));
        }
    });
    // the hull with a point outside the box
    test::oracle::run("interval.or", [](test::oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        const Tensor p = I.sup() + 1.0;
        test::oracle::check(I.unite(p), lean::Interval(I).unite(lean::Interval(Interval(p, p))));
    });
    return test::finish("lean interval unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
