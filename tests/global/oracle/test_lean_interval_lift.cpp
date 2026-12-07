// test_lean_interval_lift - Interval::lift against the CORALean oracle (its `lift`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.lift", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5}) {
            const Interval I = rnd.box(n);
            std::vector<int64_t> dims(n);
            for (int j = 0; j < n; ++j) {
                dims[j] = 2 * (n - 1 - j) + 1;
            }
            test::oracle::check(I.lift(2 * n + 1, dims), lean::Interval(I).lift(2 * n + 1, dims));
        }
    });
    return test::finish("lean interval lift");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
