// test_lean_interval_center - Interval::center against the CORALean oracle

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"
#include <cmath>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.center", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.center(), lean::Interval(I).center());
        }
    });
    // infinite bounds are no lean values: CORA's centers of R^2 and of half lines
    const double kInf = std::numeric_limits<double>::infinity();
    const Tensor whole = Interval::unbounded(2).center();
    test::check(whole.data() == std::vector<double>{0.0, 0.0}, "center: the whole space");
    const std::vector<double> up =
        Interval(Tensor({0.0, -kInf}), Tensor({kInf, kInf})).center().data();
    test::check(std::isnan(up[0]) && std::isnan(up[1]), "center: a half line has none");
    const std::vector<double> down =
        Interval(Tensor({-kInf, -kInf}), Tensor({0.0, kInf})).center().data();
    test::check(std::isnan(down[0]) && std::isnan(down[1]), "center: a half line downwards");
    return test::finish("lean interval center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
