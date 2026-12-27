// test_ellipsoid_representsa - what an ellipsoid is besides itself

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types that E represents, among those it answers.
std::vector<std::string> types_of(const Ellipsoid &E, Tol tol = std::nullopt) {
    std::vector<std::string> found;
    for (const char *type :
         {"origin", "point", "capsule", "conHyperplane", "conPolyZono", "conZonotope", "ellipsoid",
          "halfspace", "interval", "levelSet", "polytope", "probZonotope", "zonoBundle", "zonotope",
          "hyperplane", "convexSet", "emptySet", "fullspace"}) {
        if (E.representsa(type, tol)) {
            found.emplace_back(type);
        }
    }
    return found;
}

using Types = std::vector<std::string>;

/// By hand: an ellipse, a ball, a point, the origin, an interval of the line and the empty set.
void by_hand(const std::string &b) {
    const Tensor q = vec({1.0, 0.0});
    check(types_of(Ellipsoid(q, Tensor({{4.0, 0.0}, {0.0, 1.0}}))) ==
              Types{"conPolyZono", "ellipsoid", "levelSet", "convexSet"},
          b + ": an ellipse");
    check(types_of(Ellipsoid(q, Tensor({{2.0, 1.0}, {1.0, 2.0}}))) ==
              Types{"conPolyZono", "ellipsoid", "levelSet", "convexSet"},
          b + ": equal diagonal entries are no ball");
    check(types_of(Ellipsoid(q, Tensor({{4.0, 0.0}, {0.0, 4.0}}))) ==
              Types{"capsule", "conPolyZono", "ellipsoid", "levelSet", "convexSet"},
          b + ": a ball");
    check(types_of(Ellipsoid(q, Tensor::zeros({2, 2}))) ==
              Types{"point", "capsule", "conHyperplane", "conPolyZono", "conZonotope", "ellipsoid",
                    "interval", "levelSet", "polytope", "zonoBundle", "zonotope", "convexSet"},
          b + ": a point");
    check(Ellipsoid(Tensor::zeros({2, 2})).representsa("origin"), b + ": the origin");
    const Ellipsoid line(vec({1.0}), Tensor({{4.0}}));
    // CORA calls every ellipsoid of the line a hyperplane, which is a point there
    check(line.representsa("interval") && line.representsa("zonotope") &&
              !line.representsa("hyperplane") && !line.representsa("point"),
          b + ": an interval");
    check(Ellipsoid(vec({1.0}), Tensor({{0.0}})).representsa("hyperplane"), b + ": a point of R");
    const Ellipsoid none = Ellipsoid::empty(2);
    check(none.representsa("emptySet") && none.representsa("interval") &&
              !none.representsa("point") && !none.representsa("fullspace"),
          b + ": the empty set");
}

/// tol is a distance: semi-axes of 1e-4 (entries 1e-8 of Q) are zero up to 1e-3, not up to 1e-5.
void tolerance() {
    const Ellipsoid small(vec({1e-4, 0.0}), Tensor::eye(2) * 1e-8);
    check(!small.representsa("point") && small.representsa("point", 1e-3) &&
              !small.representsa("point", 1e-5),
          "tol: a point");
    check(small.representsa("origin", 1e-3) && !small.representsa("origin", 5e-5),
          "tol: the origin");
    const Ellipsoid round(Tensor({{4.0, 0.0}, {0.0, 4.004001}}));
    check(!round.representsa("capsule") && round.representsa("capsule", 2e-3) &&
              !round.representsa("capsule", 5e-4),
          "tol: radii 2 and 2.001");
}

/// Refused types, an unknown one, a negative tolerance and a batch.
void refusals() {
    const Ellipsoid E(Tensor::eye(2));
    for (const char *type : {"polyZonotope", "polygon", "parallelotope"}) {
        check(test::raises([&] { E.representsa(type); }, Error::not_supported, type), type);
    }
    check(test::raises([&] { E.representsa("ball"); }, Error::wrong_value), "unknown");
    check(test::throws([&] { E.representsa("point", -1.0); }), "a negative tolerance");
    ChecksScope off(false);
    check(E.representsa("ellipsoid"), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { by_hand(b); });
    tolerance();
    refusals();
    return test::finish("ellipsoid representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
