// test_lean_interval_matrix_expm - the exponential of an interval matrix
//
// expm_independent, bit for bit against CORALean's intervalMatrix.expmSum: the enclosure of the
// series with its remainder.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/expmInd.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // small and large norms: no halvings and several
    oracle::run("intervalMatrix.expmSum", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            for (const double scale : {0.125, 1.0, 4.0}) {
                const Interval A = rnd.box_matrix(n, n) * scale;
                const lean::IntervalMatrix L{lean::Interval(A)};
                for (const int64_t order : {1, 2, 5}) {
                    oracle::check(mat_exp::expm_independent(A, order).enclosure,
                                  L.expm_sum(order));
                }
            }
        }
    });
    return test::finish("lean interval matrix expm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
