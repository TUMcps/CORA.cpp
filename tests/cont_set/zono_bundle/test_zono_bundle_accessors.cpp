// test_zono_bundle_accessors - ZonoBundle: the dimension

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "testing.h"
#include "zono_bundle_testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ZonoBundle zono_bundle = test::two_zonotopes();
        check(zono_bundle.dim() == 2 && Set(zono_bundle)->dim() == 2,
              b + ": the dimension of the members");
        check(ZonoBundle::origin(5).dim() == 5, b + ": origin");
    });
    return test::finish("zono_bundle accessors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
