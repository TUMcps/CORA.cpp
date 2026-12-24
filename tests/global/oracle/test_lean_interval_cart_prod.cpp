// test_lean_interval_cart_prod - Interval::cart_prod against the CORALean oracle (its `cartProd`)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/cartProd_.m
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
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
    test::oracle::run("interval.cartProd", [](test::oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 1}, {20, 7}}) {
            const Interval I = rnd.box(n), J = rnd.box(m);
            test::oracle::check(I.cart_prod(J), lean::Interval(I).cart_prod(lean::Interval(J)));
        }
    });
    return test::finish("lean interval cart_prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
