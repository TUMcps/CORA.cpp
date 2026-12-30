// test_lean_interval_matrix_infimum - Interval::infimum and supremum against the CORALean oracle
//
// The two bounds of an interval matrix are also what CORA's intervalMatrix/interval returns.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/infimum.m
// ORACLE: matrixSet/@intervalMatrix/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <utility>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("intervalMatrix.infimum", [](test::oracle::Random &rnd) {
        for (const auto &[m, n] :
             {std::pair{2, 2}, std::pair{3, 4}, std::pair{5, 1}, std::pair{4, 4}}) {
            const Interval A = rnd.box_matrix(m, n);
            const lean::IntervalMatrix L{lean::Interval(A)};
            test::oracle::check(A.infimum(), L.infimum());
            test::oracle::check(A.supremum(), L.supremum());
        }
    });
    return test::finish("lean interval_matrix infimum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
