// test_zono_bundle_origin - ZonoBundle::origin: the bundle {0}

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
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
        const ZonoBundle O = ZonoBundle::origin(3);
        check(O.dim() == 3 && O.parallel_sets() == 1, b + ": one member of three dimensions");
        check(close((O.zonotopes()[0]).center().expand_dims(-1), {0, 0, 0}, 0) &&
                  (O.zonotopes()[0]).generators().matrix_transpose().shape() == Shape{3, 0},
              b + ": the center is 0 and there are no generators");
        check(O.representsa("origin"), b + ": it represents the origin");
    });
    check(test::raises([] { ZonoBundle::origin(0); }, Error::wrong_value), "origin: n < 1");
    ChecksScope off(false);
    check(ZonoBundle::origin(2).dim() == 2, "origin: the same with the checks off");
    return test::finish("zono_bundle origin");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
