// test_lean_interval_matrix_exact_square - Interval::exact_square against the CORALean oracle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/exactSquare.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("intervalMatrix.exactSquare", [](test::oracle::Random &rnd) {
        for (const int n : {2, 3, 5}) {
            const Interval A = rnd.box_matrix(n, n);
            const lean::IntervalMatrix L{lean::Interval(A)};
            test::oracle::check(A.exact_square(), L.exact_square());
        }
    });
    return test::finish("lean interval_matrix exact_square");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
