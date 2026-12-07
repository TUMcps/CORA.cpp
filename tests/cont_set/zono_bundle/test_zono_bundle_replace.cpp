// test_zono_bundle_replace - ZonoBundle::replace: a member replaced

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/replace.m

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
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ZonoBundle zono_bundle = test::two_zonotopes();
        const Zonotope W(vec({3.0, 3.0}), Tensor({{1.0, 1.0}}));
        const ZonoBundle R = zono_bundle.replace(1, W);
        check(R.parallel_sets() == 2 &&
                  close((R.zonotopes()[1]).center().expand_dims(-1), {3, 3}, 0) &&
                  close((R.zonotopes()[0]).center().expand_dims(-1), {0, 0}, 0),
              b + ": member 1 replaced, member 0 kept");
        check(close((zono_bundle.zonotopes()[1]).center().expand_dims(-1), {1, 0}, 0),
              b + ": the original is unchanged");
    });
    const ZonoBundle zono_bundle = test::two_zonotopes();
    const Zonotope W(vec({3.0, 3.0}), Tensor({{1.0, 1.0}}));
    // wrong input is refused; the same call works with the checks off
    check(test::raises([&] { zono_bundle.replace(2, W); }, Error::wrong_value),
          "replace: an index too big");
    check(test::raises([&] { zono_bundle.replace(0, Zonotope(vec({0.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "replace: a member of another dimension");
    ChecksScope off(false);
    check(zono_bundle.replace(0, W).parallel_sets() == 2, "replace: the same with the checks off");
    return test::finish("zono_bundle replace");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
