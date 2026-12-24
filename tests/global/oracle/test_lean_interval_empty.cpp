// test_lean_interval_empty - Interval::empty against the CORALean oracle, as agreement on emptiness
//
// The oracle's empty interval is the crossed one (inf = 1 > sup = 0 in every coordinate), as
// CORALean has no n x 0 matrix; CORA.cpp's has no columns. The bounds cannot agree bit for bit, so
// the test checks that both denote the empty set and have the dimension n.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/empty.m
// ORACLE: contSet/@contSet/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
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
    test::oracle::run("interval.empty", [](test::oracle::Random &) {
        for (const int n : {1, 3, 20}) {
            const std::pair<Tensor, Tensor> theirs = lean::Interval::empty(n).gather();
            bool crossed = true;
            for (int i = 0; i < n; ++i) {
                crossed = crossed && theirs.first.data()[i] > theirs.second.data()[i];
            }
            const Interval mine = Interval::empty(n);
            test::oracle::check(mine.is_empty() && mine.dim() == n,
                                crossed && theirs.first.size(-2) == n);
        }
    });
    return test::finish("lean interval empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
