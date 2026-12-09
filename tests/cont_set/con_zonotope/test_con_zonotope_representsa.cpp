// test_con_zonotope_representsa - ConZonotope::representsa: whether it is a set of another type

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conZonotope/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed answers for an interval, a segment, a point and a set without points.
void representsa_known(const std::string &b) {
    const ConZonotope box(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({1.0}));
    const ConZonotope point(vec({1.0, 2.0}), Tensor({{0.0, 0.0}}));
    const ConZonotope none(vec({0.0}), Tensor({{1.0}}), Tensor({{1.0}}), vec({3.0}));
    check(box.representsa("zonotope") && box.representsa("interval"), b + ": an interval");
    check(!segment.representsa("zonotope") && !segment.representsa("interval"),
          b + ": a segment with a constraint is neither");
    check(!box.representsa("emptySet") && !segment.representsa("emptySet") &&
              none.representsa("emptySet"),
          b + ": emptySet");
    check(point.representsa("point") && !box.representsa("point") && !point.representsa("origin") &&
              ConZonotope::origin(2).representsa("origin"),
          b + ": point and origin");
    // the types that every constrained zonotope is, and the ones that none is
    check(box.representsa("conZonotope") && box.representsa("polytope") &&
              box.representsa("convexSet") && !box.representsa("halfspace") &&
              !box.representsa("fullspace"),
          b + ": the constant types");
    const ConZonotope line(vec({0.0}), Tensor({{1.0}}));
    const ConZonotope dot(vec({1.0}), Tensor({{0.0}}));
    check(!line.representsa("hyperplane") && dot.representsa("hyperplane") &&
              !box.representsa("hyperplane"),
          b + ": a hyperplane is a point in one dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(representsa_known);
    const ConZonotope box(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { box.representsa("cube"); }, Error::wrong_value),
          "representsa: a type");
    for (const char *type :
         {"conHyperplane", "capsule", "ellipsoid", "levelSet", "parallelotope"}) {
        check(test::raises([&] { box.representsa(type); }, Error::not_supported),
              std::string("representsa: ") + type);
    }
    check(test::raises([&] { box.representsa("point", -1.0); }, Error::wrong_value),
          "representsa: tol");
    ChecksScope off(false);
    check(box.representsa("zonotope"), "representsa: the same with the checks off");
    return test::finish("con_zonotope representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
