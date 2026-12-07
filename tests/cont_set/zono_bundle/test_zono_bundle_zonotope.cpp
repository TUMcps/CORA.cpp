// test_zono_bundle_zonotope - ZonoBundle::zonotope: the member of least volume

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zonoBundle/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
        const Zonotope big(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}));
        const Zonotope small(vec({0.5, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.25}}));
        check(close((ZonoBundle({big, small}).zonotope()).generators(), small.generators(), 0),
              b + ": the member of volume 0.125 (before 2)");
        check(close((ZonoBundle({small, big}).zonotope()).center(), small.center(), 0),
              b + ": the order does not matter");
        check(close((ZonoBundle({big, big}).zonotope()).generators(), big.generators(), 0),
              b + ": a tie gives the first");
        check((ZonoBundle::origin(2).zonotope()).generators().matrix_transpose().shape() ==
                  Shape{2, 0},
              b + ": a point is its own member");
    });
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    // wrong input is refused; the same call works with the checks off
    check(test::raises([&] { ZonoBundle({Zonotope::stack({Z, Z})}).zonotope(); },
                       Error::not_supported),
          "zonotope: a batch");
    ChecksScope off(false);
    check(test::two_zonotopes().zonotope().dim() == 2, "zonotope: the same with the checks off");
    return test::finish("zono_bundle zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
