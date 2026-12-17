// test_zonotope_reduce_meth_f - Zonotope reduce_meth_f: merging correlated generators
//
// Hand case: the shortest generator joins the most correlated one (the first of a tie). The stated
// property on random zonotopes: the result holds the zonotope and has at most n generators.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethF.m
// PROPERTY: contSet/@zonotope/private/priv_reduceMethF.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the stated property on random zonotopes
        Rng rng(2026);
        const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.1, 0.1}}));
        const Zonotope R = Z.reduce_meth_f();
        check(R.nr_generators() == 2 && test::encloses(rng, Z, R), b + ": two generators");
        // the shortest generator joined the first one: the box of P^-1 Z for P = [[1.1 .1], [0 1]]
        const Tensor P = Tensor({{1.1, 0.1}, {0.0, 1.0}}).matrix_transpose();
        const Zonotope expected = Z.linear_map(P.pinv()).box().linear_map(P);
        check(close(R.generators(), expected.generators(), 1e-12),
              b + ": the merged parallelotope");
        check(close(R.center(), Z.center()), b + ": the center stays");
        const Zonotope few(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}}));
        check(close(few.reduce_meth_f().generators(), few.generators(), 1e-12),
              b + ": few generators");
        test::check_reduction(
            "methF", rng, [](const Zonotope &Y, int) { return Y.reduce_meth_f(); },
            [](int, int64_t n) { return n; });
    });
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}, {2.0}})).reduce_meth_f().nr_generators() == 1,
          ".reduce_meth_f(): valid with the checks off");
    return test::finish("zonotope reduce_meth_f");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
