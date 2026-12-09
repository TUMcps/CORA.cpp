// test_zono_bundle_from - ZonoBundle::from: a zonotope or an interval as a bundle of one member

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/zonoBundle.m
// CORA: contSet/@interval/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.5}, {0.0, 1.0}}));
        const ZonoBundle from_zonotope = ZonoBundle::from(Z);
        check(from_zonotope.parallel_sets() == 1 &&
                  close((from_zonotope.zonotopes()[0]).center(), Z.center(), 0) &&
                  close((from_zonotope.zonotopes()[0]).generators(), Z.generators(), 0),
              b + ": a zonotope is its own member");
        const ZonoBundle from_box = ZonoBundle::from(Interval(vec({0.0, -1.0}), vec({2.0, 1.0})));
        check(from_box.parallel_sets() == 1 &&
                  close((from_box.zonotopes()[0]).center().expand_dims(-1), {1, 0}, 0) &&
                  close((from_box.zonotopes()[0]).generators().matrix_transpose(), {1, 0, 0, 1}, 0),
              b + ": an interval is the zonotope of its center and radius");
        check(close(from_box.interval().sup(), {2, 1}, 0), b + ": the interval is the same");
    });
    // wrong input is refused; the same call works with the checks off
    check(test::raises([] { ZonoBundle::from(Interval::empty(2)); }, Error::not_supported),
          "from: the empty interval has no zonotope");
    ChecksScope off(false);
    check(ZonoBundle::from(Interval(vec({0.0}), vec({1.0}))).dim() == 1,
          "from: the same with the checks off");
    return test::finish("zono_bundle from");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
