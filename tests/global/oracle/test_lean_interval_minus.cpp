// test_lean_interval_minus - Interval::minus against the CORALean oracle (its `minus`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.minus", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            test::oracle::check(I.minus(J), lean::Interval(I).minus(lean::Interval(J)));
        }
    });
    return test::finish("lean interval minus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
