// test_lean_interval_cat - Interval::cat against the CORALean oracle (its `cat`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/cat.m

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
    test::oracle::run("interval.cat", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            for (const int dim : {1, 2}) {
                test::oracle::check(Interval::cat(dim, {I, J}),
                                    lean::Interval(I).cat(lean::Interval(J), dim));
            }
        }
    });
    return test::finish("lean interval cat");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
