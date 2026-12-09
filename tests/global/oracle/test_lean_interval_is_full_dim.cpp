// test_lean_interval_is_full_dim - Interval::is_full_dim against the CORALean oracle (its
//
// `isFullDim`)
//
// The flat interval is checked where the oracle compares strictly by the machine's order at
// nearest. The oracles before batch 5 add a margin there that rounds away and read a zero width as
// positive, so with them only intervals of positive width are compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/isFullDim.m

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
    test::oracle::run("interval.isFullDim", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.is_full_dim(), lean::Interval(I).is_full_dim());
            if (!test::oracle::nearest_is_strict()) {
                continue;
            }
            // a flat interval: the first coordinate has no width
            const Tensor flat = I.inf().slice(-1, 0, 1), rest = I.inf().slice(-1, 1, n);
            const Interval F(Tensor::concat({flat, rest}, -1),
                             Tensor::concat({flat, I.sup().slice(-1, 1, n)}, -1));
            test::oracle::check(F.is_full_dim(), lean::Interval(F).is_full_dim());
        }
    });
    return test::finish("lean interval is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
