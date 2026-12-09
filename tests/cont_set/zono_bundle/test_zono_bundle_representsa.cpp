// test_zono_bundle_representsa - ZonoBundle::representsa

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@zonoBundle/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ZonoBundle zono_bundle = test::two_zonotopes();
        const Zonotope box(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        check(ZonoBundle::origin(2).representsa("origin") && !zono_bundle.representsa("origin"),
              b + ": origin");
        check(ZonoBundle::empty(2).representsa("emptySet") && !zono_bundle.representsa("emptySet"),
              b + ": emptySet");
        // the types that every bundle is, and the ones that none is
        check(zono_bundle.representsa("conZonotope") && zono_bundle.representsa("polytope") &&
                  zono_bundle.representsa("zonoBundle") && zono_bundle.representsa("convexSet"),
              b + ": the types every bundle is");
        check(!zono_bundle.representsa("halfspace") && !zono_bundle.representsa("fullspace") &&
                  !zono_bundle.representsa("hyperplane") &&
                  !zono_bundle.representsa("probZonotope"),
              b + ": the types no bundle is");
        check(ZonoBundle({box, box}).representsa("interval") &&
                  !zono_bundle.representsa("interval"),
              b + ": interval: every member an interval");
        check(ZonoBundle::origin(1).representsa("interval"), b + ": interval: one dimension");
    });
    const ZonoBundle zono_bundle = test::two_zonotopes();
    // wrong input is refused; the same call works with the checks off
    check(test::raises([&] { zono_bundle.representsa("point"); }, Error::not_supported),
          "representsa: point");
    check(test::raises([&] { zono_bundle.representsa("capsule"); }, Error::not_supported),
          "representsa: capsule");
    check(test::raises([&] { zono_bundle.representsa("nonsense"); }, Error::wrong_value),
          "representsa: a name");
    ChecksScope off(false);
    check(zono_bundle.representsa("polytope"), "representsa: the same with the checks off");
    return test::finish("zono_bundle representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
