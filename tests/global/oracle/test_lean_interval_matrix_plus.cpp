// test_lean_interval_matrix_plus - Interval::plus against the CORALean oracle
//
// The sum with an interval matrix is the oracle's plus; a matrix or a number is the same with a
// point matrix.

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/tensor/tensor.h"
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
    test::oracle::run("intervalMatrix.plus", [](test::oracle::Random &rnd) {
        for (const auto &[m, n] : {std::pair{2, 2}, std::pair{3, 4}, std::pair{5, 1}}) {
            const Interval A = rnd.box_matrix(m, n), B(rnd.box_matrix(m, n));
            const lean::IntervalMatrix LA{lean::Interval(A)};
            test::oracle::check(A.plus(B), LA.plus(lean::Interval(B)));
            const Tensor M = rnd.matrix(m, n);
            test::oracle::check(A + M, LA.plus(lean::Interval::from(M, M)));
            const Tensor S = M.full_like(M.shape(), 0.75);
            test::oracle::check(A + 0.75, LA.plus(lean::Interval::from(S, S)));
        }
    });
    return test::finish("lean interval_matrix plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
