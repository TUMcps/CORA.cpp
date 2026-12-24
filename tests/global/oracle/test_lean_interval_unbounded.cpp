// test_lean_interval_unbounded - Interval::unbounded against the CORALean oracle (its `Inf`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/Inf.m
// ORACLE: contSet/@contSet/Inf.m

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
    test::oracle::run("interval.Inf", [](test::oracle::Random &) {
        for (const int n : {1, 2, 20}) {
            test::oracle::check(Interval::unbounded(n), lean::Interval::unbounded(n));
        }
    });
    return test::finish("lean interval unbounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
