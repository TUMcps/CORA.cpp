// test_zono_bundle_empty - ZonoBundle::empty: the bundle without points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonoBundle/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cmath>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The empty bundle is the points 0 and e_1; no point lies in both.
void empty_set_data(const std::string &b) {
    const ZonoBundle E = ZonoBundle::empty(3);
    check(E.dim() == 3 && E.parallel_sets() == 2, b + ": dimension 3, two members");
    check(test::close((E.zonotopes()[0]).center().expand_dims(-1), {0.0, 0.0, 0.0}, 0),
          b + ": the origin");
    check(test::close((E.zonotopes()[1]).center().expand_dims(-1), {1.0, 0.0, 0.0}, 0),
          b + ": e_1");
    check((E.zonotopes()[0]).generators().matrix_transpose().shape() == Shape{3, 0},
          b + ": no generators");
    check(E.interval().is_empty(), b + ": its interval enclosure is empty");
    check(E.center().shape() == Shape{3} && std::isnan(E.center().data()[0]),
          b + ": its center is NaN");
    check(!E.contains(vec({0.0, 0.0, 0.0})) && !E.contains(vec({1.0, 0.0, 0.0})),
          b + ": it contains no point");
    check(!E.is_full_dim(), b + ": it has no interior");
}

/// A dimension below one is refused; the same call with the checks off.
void checks_and_their_switch() {
    check(test::raises([] { ZonoBundle::empty(0); }, Error::wrong_value), "empty: dimension 0");
    check(test::raises([] { ZonoBundle::empty(-1); }, Error::wrong_value), "empty: negative");
    ChecksScope off(false);
    check(ZonoBundle::empty(2).dim() == 2, "empty: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(empty_set_data);
    checks_and_their_switch();
    return test::finish("zono_bundle empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
