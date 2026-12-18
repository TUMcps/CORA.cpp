// test_con_poly_zono_cart_prod - the product holds (x0, x0)

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/cartProd_.m
// CORA: contSet/@conPolyZono/private/priv_updateConstraints.m
// PROPERTY: contSet/@conPolyZono/private/priv_updateConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    // the product of a set with itself
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        check(in_box(S.cart_prod(S), {x0[0], x0[1], x0[0], x0[1]}) && S.cart_prod(S).dim() == 4,
              bk + ": cart_prod");
    });
    // the constraints of a product are the block diagonal of both and the stacked offsets
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const ConPolyZono S = ConPolyZono::generate_random(rng, 2);
        const ConPolyZono T = ConPolyZono::generate_random(rng, 2);
        const ConPolyZono P = S.cart_prod(T);
        // the offsets are stacked
        const std::vector<double> b = P.b().data(), bs = S.b().data(), bt = T.b().data();
        bool stacked = b.size() == bs.size() + bt.size();
        for (std::size_t i = 0; stacked && i < bs.size(); ++i) {
            stacked = b[i] == bs[i];
        }
        for (std::size_t i = 0; stacked && i < bt.size(); ++i) {
            stacked = b[bs.size() + i] == bt[i];
        }
        check(stacked && P.A().size(1) == S.A().size(1) + T.A().size(1) &&
                  P.constraints().num_monomials() ==
                      S.constraints().num_monomials() + T.constraints().num_monomials(),
              "cart_prod: the constraints are the block diagonal");
    }
    check(test::raises([] { (void)known().cart_prod(ConPolyZono::origin(0)); }, Error::wrong_value),
          "cart_prod: a set of no dimension");
    {
        ChecksScope off(false);
        (void)known().cart_prod(ConPolyZono::origin(1));
    }
    return test::finish("con_poly_zono cart_prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
