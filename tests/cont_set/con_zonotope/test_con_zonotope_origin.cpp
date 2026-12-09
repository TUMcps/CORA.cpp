// test_con_zonotope_origin - ConZonotope::origin: the set {0}

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ConZonotope O = ConZonotope::origin(3);
        check(O.dim() == 3 && close(O.c().expand_dims(-1), {0, 0, 0}, 0), b + ": the center is 0");
        check(O.generators().matrix_transpose().shape() == Shape{3, 0} && O.A().shape()[0] == 0,
              b + ": no generators, no constraints");
        check(O.interval().sup().abs().sum().item() == 0, b + ": the interval is the origin");
        check(O.representsa("origin"), b + ": it represents the origin");
    });
    check(test::raises([] { ConZonotope::origin(0); }, Error::wrong_value), "origin: n < 1");
    ChecksScope off(false);
    check(ConZonotope::origin(2).dim() == 2, "origin: the same with the checks off");
    return test::finish("con_zonotope origin");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
