// test_zono_bundle_class - ZonoBundle: the constructor, its checks and the interface of a set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Two planar zonotopes: a box and a segment.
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

/// The operations refuse wrong arguments; each message names the operation the user called.
void operations_refuse() {
    // a bundle, an empty one (two disjoint boxes), a batch and a bundle in 3-D
    const Zonotope box(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope far(Tensor({5.0, 5.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const ZonoBundle S({box, box});
    const ZonoBundle empty({box, far});
    const ZonoBundle B({Zonotope(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}))});
    const ZonoBundle three({Zonotope(Tensor({0.0, 0.0, 0.0}), Tensor({{1.0, 0.0, 0.0}}))});
    const Error::Id size = Error::dimension_mismatch;
    test::refuses_all({
        {"enclose with an empty bundle",
         [&] { S.enclose(Tensor({{1.0, 0.0}, {0.0, 1.0}}), empty); }, Error::not_supported,
         "ZonoBundle.enclose"},
        {"split of a batch", [&] { B.split(); }, Error::not_supported, "ZonoBundle.split"},
        {"unite of other dimensions", [&] { S.unite(three); }, size, "ZonoBundle.unite"},
        {"unite with an interval of 3 dimensions",
         [&] { S.unite(Interval(Tensor({0.0, 0.0, 0.0}), Tensor({1.0, 1.0, 1.0}))); }, size,
         "ZonoBundle.unite"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { members_and_class(b); });
    checks_and_their_switch();
    operations_refuse();
    return test::finish("zono_bundle class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
