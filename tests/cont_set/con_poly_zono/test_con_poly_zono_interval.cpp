// test_con_poly_zono_interval - the interval, the zonotope and the polynomial part hold x0

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/interval.m
// CORA: contSet/@conPolyZono/zonotope.m
// CORA: contSet/@conPolyZono/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        check(in_box(S, x0) && in_box(S.zonotope(), x0) && in_box(S.poly_zonotope(), x0),
              bk + ": the enclosures");
    });
    {
        ChecksScope off(false);
        (void)known().interval();
    }
    return test::finish("con_poly_zono interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
