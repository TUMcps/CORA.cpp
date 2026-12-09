// test_lean_interval_dirac - Interval::dirac against the CORALean oracle
//
// An interval [2^-100, 1] misses 0: its dirac is exactly 0. The oracles before batch 5 compare with
// a margin that rounds away at nearest and answer the other way, so with them the exact mode leaves
// it out.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/dirac.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.dirac", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            for (const int64_t order : {0, 1, 2, 3}) {
                test::oracle::check(I.dirac(order), lean::Interval(I).dirac(order));
            }
        }
        if (test::oracle::nearest_is_strict()) {
            const Interval tiny(test::vec({std::ldexp(1.0, -100)}), test::vec({1.0}));
            test::oracle::check(tiny.dirac(0), lean::Interval(tiny).dirac(0));
        }
    });
    return test::finish("lean interval dirac");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
