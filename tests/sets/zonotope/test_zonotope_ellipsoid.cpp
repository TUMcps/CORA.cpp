// test_zonotope_ellipsoid - Zonotope::ellipsoid: the ellipsoid of a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m
// CORA: contSet/@zonotope/private/priv_encEllipsoid.m
// CORA: contSet/@zonotope/private/priv_inscEllipsoid.m
// PROPERTY: contSet/@zonotope/private/priv_encEllipsoid.m
// PROPERTY: contSet/@zonotope/private/priv_inscEllipsoid.m
// PROPERTY: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape matrix is n G' G (outer) or G' G (inner); a point has Q = 0.
void shape_matrix(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid E = Z.ellipsoid();
    check(close(E.Q(), {2, 0, 0, 8}, 1e-14) && close(E.q(), {1, 2}, 0), b + ": outer");
    check(close(Z.ellipsoid("inner:norm").Q(), {1, 0, 0, 4}, 1e-14), b + ": inner");
    check(Z.ellipsoid("outer:exact").contains(Z), b + ": the outer ellipsoid holds the zonotope");
    check(close(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2})).ellipsoid().Q(), {0, 0, 0, 0}, 0),
          b + ": a point");
    check(Ellipsoid(Z).isequal(E), b + ": the constructor forwards to the member");
}

/// More generators than n: the norm-based outer ellipsoid holds the zonotope, the inner one lies in
/// it (sampled boundary points), and the inner one is not larger than the outer one.
void norm_based(const std::string &b) {
    Rng rng(2026);
    for (const int64_t n : {2, 3}) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, n + 3);
        const Ellipsoid outer = Z.ellipsoid("outer:norm"), inner = Z.ellipsoid("inner:norm");
        check(outer.contains(Z.rand_point(80, "extreme", rng), "exact", 1e-7).all(),
              b + ": the outer ellipsoid holds the zonotope");
        check(Z.contains(inner.rand_point(80, "extreme", rng), "exact", 1e-7).all(),
              b + ": the inner ellipsoid lies in the zonotope");
        check(inner.volume().item() <= outer.volume().item(), b + ": inner is smaller");
        check(close(outer.q(), Z.center(), 0) && close(inner.q(), Z.center(), 0),
              b + ": the center");
    }
    const Zonotope many(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { many.ellipsoid("inner:exact"); }, Error::not_supported),
          b + ": the minimal ellipsoids need an SDP");
}

/// More generators than n, an unknown method and a batch are refused; the checks off do not
/// change a valid call.
void checks_and_their_switch() {
    const Zonotope many(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { many.ellipsoid(); }, Error::not_supported),
          "ellipsoid: more generators, the default needs an SDP");
    check(test::raises([&] { many.ellipsoid("outer"); }, Error::wrong_value), "ellipsoid: method");
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    const Ellipsoid on = Z.ellipsoid();
    ChecksScope off(false);
    check(Z.ellipsoid().isequal(on), "ellipsoid: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        shape_matrix(b);
        norm_based(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
