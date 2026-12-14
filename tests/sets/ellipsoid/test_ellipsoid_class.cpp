// test_ellipsoid_class - the constructors of Ellipsoid: forms, defaults, checks and refusals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@ellipsoid/ellipsoid.m
// CORA: contSet/@interval/ellipsoid.m
// CORA: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h" // IWYU pragma: keep
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The forms of CORA's constructor: with and without a center, the tolerance, the batch.
void constructor_forms(const std::string &b) {
    const Tensor Q({{4.0, 0.0}, {0.0, 1.0}});
    const Ellipsoid centered(vec({1.0, 2.0}), Q);
    check(close(centered.Q(), Q, 0) && close(centered.q(), {1, 2}, 0), b + ": Q and q");
    check(centered.dim() == 2 && centered.class_name() == "Ellipsoid", b + ": dimension and name");
    const Ellipsoid origin(Q);
    check(close(origin.q(), {0, 0}, 0) && origin.q().shape() == Shape{2},
          b + ": the center defaults to the origin");
    check(Ellipsoid(Q, 1e-6).tol() == 1e-6, b + ": a tolerance alone");
    check(Ellipsoid(vec({0.0, 0.0}), Q, 1e-6).tol() == 1e-6, b + ": the tolerance is kept");
    check(Ellipsoid(Q).tol() == default_tol(Q.dtype()), b + ": the default is the repository one");
    const Set via_set = centered;
    check(via_set.is<Ellipsoid>() && via_set.class_id() == ClassId::ellipsoid,
          b + ": a Set holds it as its class");
    const Ellipsoid batch(Tensor::zeros({3, 2}), Tensor::zeros({3, 2, 2}));
    check(batch.dim() == 2 && batch.Q().shape() == Shape{3, 2, 2}, b + ": a batch of three");
    // asymmetry and a negative eigenvalue within tol are accepted, as CORA does
    check(!test::throws([&] { Ellipsoid(Tensor({{1.0, 1e-8}, {0.0, 1.0}}), 1e-6); }),
          b + ": an asymmetry below tol");
    check(!test::throws([&] { Ellipsoid(Tensor({{1.0, 0.0}, {0.0, -1e-8}}), 1e-6); }),
          b + ": an eigenvalue above -tol");
}

/// What the constructor refuses, and the same input with the checks off.
void refusals() {
    const Tensor Q({{4.0, 0.0}, {0.0, 1.0}});
    const auto refused = [](const Tensor &q, const Tensor &Qm) {
        return test::raises([&] { Ellipsoid(q, Qm); }, Error::wrong_input_in_constructor);
    };
    check(refused(vec({0.0, 0.0}), Tensor({{1.0, 2.0, 3.0}, {0.0, 1.0, 1.0}})),
          "Ellipsoid: Q is square");
    check(refused(vec({0.0}), Q), "Ellipsoid: q has an entry per row of Q");
    check(refused(Tensor({{0.0, 0.0}}), Q), "Ellipsoid: q is a vector");
    check(refused(Q, vec({0.0, 0.0})), "Ellipsoid: the center comes first");
    check(refused(vec({0.0, 0.0}), Tensor({{1.0, 0.5}, {0.0, 1.0}})), "Ellipsoid: Q symmetric");
    check(refused(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, -1.0}})), "Ellipsoid: Q psd");
    check(refused(vec({0.0, std::nan("")}), Q), "Ellipsoid: q finite");
    check(refused(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, INFINITY}})), "Ellipsoid: Q finite");
    check(refused(vec({0.0}), Tensor::zeros({0, 0})), "Ellipsoid: a Q without entries, q of one");
    check(test::raises([&] { Ellipsoid(Q, -1.0); }, Error::wrong_value),
          "Ellipsoid: the tolerance is nonnegative");
    check(test::raises([&] { Ellipsoid(Tensor::zeros({2, 2}), Tensor::zeros({3, 2, 2})); },
                       Error::wrong_input_in_constructor),
          "Ellipsoid: one batch shape");
    // with the checks off the same valid call builds the same set, and an asymmetric Q is kept
    const Ellipsoid on(vec({1.0, 2.0}), Q);
    ChecksScope off(false);
    const Ellipsoid same(vec({1.0, 2.0}), Q);
    check(close(same.Q(), on.Q(), 0) && close(same.q(), on.q(), 0),
          "Ellipsoid: the same with the checks off");
    const Ellipsoid kept(Tensor({{1.0, 0.5}, {0.0, 1.0}}));
    check(close(kept.Q(), {1, 0.5, 0, 1}, 0), "Ellipsoid: no check, no refusal");
}

/// The ellipsoid of an interval: n times its diagonal shape; radii below 5e-3 are widened to it.
void from_interval(const std::string &b) {
    const Interval box(vec({0.0, 0.0}), vec({2.0, 1.0}));
    const Ellipsoid E(box);
    check(close(E.Q(), {2, 0, 0, 0.5}, 1e-14) && close(E.q(), {1, 0.5}, 0), b + ": n diag(rad^2)");
    const Ellipsoid thin(Interval(vec({0.0, 0.0}), vec({2.0, 0.002})));
    check(close(thin.Q(), {2, 0, 0, 2 * 5e-3 * 5e-3}, 1e-14),
          b + ": a thin edge is widened to 5e-3");
    // the ellipsoid holds the interval, by its corners
    check(E.contains(box), b + ": holds the interval");
    check(Ellipsoid(Interval(vec({1.0}), vec({3.0}))).Q().item() == 1.0, b + ": one dimension");
}

/// The ellipsoid of n independent generators is n G G' (outer) or G G' (inner); a point has Q = 0.
void from_zonotope(const std::string &b) {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    check(close(Ellipsoid(Z).Q(), {2, 0, 0, 8}, 1e-14) && close(Ellipsoid(Z).q(), {1, 2}, 0),
          b + ": outer");
    check(close(Ellipsoid(Z, "inner:norm").Q(), {1, 0, 0, 4}, 1e-14), b + ": inner");
    check(Ellipsoid(Z, "outer:exact").contains(Z), b + ": the outer ellipsoid holds the zonotope");
    check(close(Ellipsoid(Zonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2}))).Q(), {0, 0, 0, 0}, 0),
          b + ": a point");
}

/// Intervals with a flat edge, the inner mode, zonotopes with more generators and a batch are
/// refused.
void conversion_refusals() {
    const Interval flat(vec({0.0, 0.0}), vec({1.0, 0.0}));
    check(test::raises([&] { Ellipsoid E(flat); }, Error::not_supported),
          "Ellipsoid(I): a flat edge");
    check(test::raises([&] { Ellipsoid E(flat, "inner"); }, Error::not_supported),
          "Ellipsoid(I): inner");
    check(test::raises([&] { Ellipsoid E(flat, "middle"); }, Error::wrong_value),
          "Ellipsoid(I): mode");
    const Zonotope many(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(test::raises([&] { Ellipsoid E(many); }, Error::not_supported),
          "Ellipsoid(Z): more generators");
    check(test::raises([&] { Ellipsoid E(many, "outer"); }, Error::wrong_value),
          "Ellipsoid(Z): mode");
    ChecksScope off(false);
    check(Ellipsoid(Interval(vec({0.0, 0.0}), vec({1.0, 2.0}))).dim() == 2,
          "Ellipsoid(I): works with the checks off");
}

/// The operations refuse a batch where they take a single ellipsoid, and wrong arguments; each
/// message names the operation the user called.
void operations_refuse() {
    // an ellipsoid and a batch of three
    const Ellipsoid E(Tensor({{2.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid B(
        Tensor::zeros({3, 2}),
        Tensor::from_data({2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0}, {3, 2, 2}));
    Rng rng(1);
    const Error::Id no = Error::not_supported;
    test::refuses_all({
        {"distance of a batch", [&] { B.distance(Tensor({0.0, 0.0})); }, no, "Ellipsoid.distance"},
        {"a center as a matrix", [&] { Ellipsoid::generate_random(rng, 2, Tensor::zeros({1, 2})); },
         Error::wrong_value, "Ellipsoid.generate_random"},
        {"an infinite sigma_sq_prev",
         [&] {
             E.intersect_strip(Tensor({{1.0, 0.0}}), 0.1, Tensor({0.0}),
                               std::numeric_limits<double>::infinity());
         },
         Error::wrong_value, "Ellipsoid.intersect_strip"},
        {"is_intersecting of a batch", [&] { B.is_intersecting(E); }, no,
         "Ellipsoid.is_intersecting"},
        {"plus of a batch", [&] { B.plus(E); }, no, "Ellipsoid.plus"},
        {"unite of a batch", [&] { B.unite(E); }, no, "Ellipsoid.unite"},
        {"zonotope of a batch", [&] { B.zonotope(); }, no, "Ellipsoid.zonotope"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        constructor_forms(b);
        from_interval(b);
        from_zonotope(b);
    });
    refusals();
    conversion_refusals();
    operations_refuse();
    return test::finish("ellipsoid class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
