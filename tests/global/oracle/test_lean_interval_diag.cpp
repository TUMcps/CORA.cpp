// test_lean_interval_diag - Interval::diag against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/diag.m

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
    test::oracle::run("interval.diag", [](test::oracle::Random &rnd) {
        for (const int n : {1, 2, 5, 20}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.diag(), lean::Interval(I).diag());
        }
    });
    return test::finish("lean interval diag");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
