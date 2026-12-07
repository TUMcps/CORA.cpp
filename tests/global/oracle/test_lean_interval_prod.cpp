// test_lean_interval_prod - Interval::prod against the CORALean oracle (its `prod`)
//
// The product of the rows of an interval matrix is a row, in the oracle (from batch 5) and in
// CORA.cpp. The oracles before gave a column; with them the matrix is not compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/prod.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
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
    test::oracle::run("interval.prod", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 12}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.prod(), lean::Interval(I).prod());
        }
        const Tensor c = rnd.matrix(6, 3), r = Tensor::from_data({0.5, 0.25, 1.0}, {1, 3});
        const Interval M = Interval::matrix(c - r, c + r);
        const lean::Interval theirs = lean::Interval(M).prod();
        if (theirs.inf().rows() == 1) {
            test::oracle::check(M.prod(1), theirs);
        } else {
            test::oracle::skipped(
                "the oracle's interval.prod of a matrix is a column (older oracle)");
        }
    });
    return test::finish("lean interval prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
