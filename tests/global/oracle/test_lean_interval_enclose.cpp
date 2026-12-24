// test_lean_interval_enclose - Interval::enclose against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/enclose.m
// ORACLE: contSet/@contSet/enclose.m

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
    test::oracle::run("interval.enclose", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n), J = rnd.box(n);
            test::oracle::check(I.enclose(J), lean::Interval(I).enclose(lean::Interval(J)));
        }
    });
    return test::finish("lean interval enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
