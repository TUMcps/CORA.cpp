// test_lean_interval_matrix_interval_matrix - Interval::from_center_delta against the oracle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: matrixSet/@intervalMatrix/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/interval_matrix_testing.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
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
    test::oracle::run("interval.intervalMatrix", [](test::oracle::Random &rnd) {
        for (const auto &[m, n] : {std::pair{2, 2}, std::pair{3, 4}, std::pair{5, 1}}) {
            // the oracle's constructor at a center and a nonnegative radius of exact doubles
            const Interval box = rnd.box_matrix(m, n);
            const Interval A = test::interval_matrix(box.center(), box.half_width());
            test::oracle::check(
                A, lean::Interval::interval_matrix(lean::Tensor::from(box.center()),
                                                   lean::Tensor::from(box.half_width())));
        }
    });
    return test::finish("lean interval_matrix constructor");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
