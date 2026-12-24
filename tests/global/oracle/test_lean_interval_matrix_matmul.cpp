// test_lean_interval_matrix_matmul - Interval::matmul against the CORALean oracle
//
// The product with an interval matrix is the oracle's mtimes; the product with a matrix of numbers
// is the same with a point matrix.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <tuple>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("intervalMatrix.mtimes", [](test::oracle::Random &rnd) {
        for (const auto &[m, n, p] :
             {std::tuple{2, 2, 2}, std::tuple{3, 4, 2}, std::tuple{1, 5, 3}}) {
            const Interval A = rnd.box_matrix(m, n), B(rnd.box_matrix(n, p));
            const lean::IntervalMatrix LA{lean::Interval(A)}, LB{lean::Interval(B)};
            test::oracle::check(A.matmul(B), LA.matmul(LB.interval()));
            const Tensor M = rnd.matrix(n, p), N = rnd.matrix(p, m);
            const lean::Interval point_M = lean::Interval::from(M, M);
            test::oracle::check(A.matmul(M), LA.matmul(point_M));
            const lean::IntervalMatrix point_N{lean::Interval::from(N, N)};
            test::oracle::check(A.linear_map(N), point_N.matmul(LA.interval()));
            const Interval x = rnd.box(n);
            test::oracle::check(A.matmul(x), LA.matmul(lean::Interval(x)));
        }
    });
    return test::finish("lean interval_matrix matmul");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
