// test_lean_interval_interval_matrix - Interval::interval_matrix against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.intervalMatrix", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // the oracle's constructor at CORA.cpp's center and radius (exact doubles)
            const Interval I = rnd.box(n);
            const Interval M = Interval::horzcat({I, rnd.box(n), rnd.box(n)});
            for (const Interval &B : {I, M}) {
                test::oracle::check(B.interval_matrix(), lean::Interval::interval_matrix(
                                                             lean::Tensor::from(B.center()),
                                                             lean::Tensor::from(B.half_width())));
            }
        }
    });
    return test::finish("lean interval interval_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
