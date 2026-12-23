// test_lean_interval_origin - Interval::origin against the CORALean oracle (its `origin`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/origin.m
// ORACLE: contSet/@contSet/origin.m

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
    test::oracle::run("interval.origin", [](test::oracle::Random &) {
        for (const int n : {1, 2, 5, 20}) {
            test::oracle::check(Interval::origin(n), lean::Interval::origin(n));
        }
    });
    return test::finish("lean interval origin");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
