// test_zono_bundle_class - ZonoBundle: the constructor, its checks and the interface of a set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two planar zonotopes: an interval and a segment.
std::vector<Zonotope> two_members() {
    return {Zonotope(vec({1.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})),
            Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}))};
}

/// The bundle stores its members in order and is a set of the class with CORA's precedence.
void members_and_class(const std::string &b) {
    const ZonoBundle bundle(two_members());
    check(bundle.parallel_sets() == 2 && bundle.dim() == 2, b + ": two members of dimension 2");
    check(test::close((bundle.zonotopes()[1]).generators().matrix_transpose(), {1.0, 1.0}, 0),
          b + ": members in order");
    const Set S(bundle);
    check(S.is<ZonoBundle>() && S.class_name() == "ZonoBundle", b + ": a Set holds it");
    check(precedence(ClassId::zono_bundle) == 100, b + ": CORA's precedence");
    check(S->is_bounded(), b + ": through the set interface");
}

/// A list that is empty, mixes dimensions or batch shapes is refused; a valid one passes with the
/// checks off.
void checks_and_their_switch() {
    const Zonotope Z1(vec({0.0, 0.0}), Tensor({{1.0, 1.0}})), Z3(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([] { ZonoBundle(std::vector<Zonotope>{}); },
                       Error::wrong_input_in_constructor),
          "ZonoBundle: an empty list");
    check(test::raises([&] { ZonoBundle({Z1, Z3}); }, Error::wrong_input_in_constructor),
          "ZonoBundle: members of two dimensions");
    check(test::raises([&] { ZonoBundle({Z1, Zonotope::stack({Z1, Z1})}); },
                       Error::wrong_input_in_constructor),
          "ZonoBundle: a batch and a single member");
    ChecksScope off(false);
    check(ZonoBundle({Z1, Z1}).parallel_sets() == 2, "ZonoBundle: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { members_and_class(b); });
    checks_and_their_switch();
    return test::finish("zono_bundle class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
