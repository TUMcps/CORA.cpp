// test_lean_interval_enclose_points - Interval::enclose_points against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.enclosePoints", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5}) {
            const Tensor points = rnd.matrix(n, 7);
            test::oracle::check(Interval::enclose_points(points.matrix_transpose()),
                                lean::Interval::enclose_points(lean::Tensor::from(points)));
        }
    });
    return test::finish("lean interval enclose_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
