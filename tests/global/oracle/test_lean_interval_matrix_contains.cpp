// test_lean_interval_matrix_contains - Interval::contains against the CORALean oracle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/tensor.h"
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
    test::oracle::run("intervalMatrix.contains", [](test::oracle::Random &rnd) {
        for (const auto &[m, n] : {std::pair{2, 2}, std::pair{3, 4}, std::pair{5, 1}}) {
            const Interval A = rnd.box_matrix(m, n);
            const lean::IntervalMatrix L{lean::Interval(A)};
            // the center and the bounds are in, a shifted matrix is out; tol 0 and a tolerance
            const Tensor shifted = A.center() + 5.0;
            for (const Tensor &M : {A.center(), A.infimum(), A.sup(), shifted}) {
                for (const double tol : {0.0, 0.0009765625}) {
                    const lean::Tensor M_lean = lean::Tensor::from(M);
                    test::oracle::check(A.contains(M, tol), L.contains(M_lean, tol));
                }
            }
        }
    });
    return test::finish("lean interval_matrix contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
