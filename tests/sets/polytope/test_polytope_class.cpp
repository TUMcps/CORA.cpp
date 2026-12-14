// test_polytope_class - the constructors of Polytope: forms, processing of the data and refusals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@polytope/polytope.m
// CORA: contSet/@interval/polytope.m
// PROPERTY: contSet/@polytope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The halfspace forms, the vertex form and the processing the constructor does.
void constructor_forms(const std::string &b) {
    const Tensor A({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}});
    const Polytope P(A, vec({1.0, 2.0, 3.0, 4.0}));
    check(P.dim() == 2 && P.is_h_rep() && !P.is_v_rep() && P.class_name() == "Polytope",
          b + ": halfspaces: dimension and form");
    check(P.Ae().shape() == Shape{0, 2} && P.be().shape() == Shape{0},
          b + ": without equalities Ae has no rows");
    const Polytope with_equality(A, vec({1.0, 2.0, 3.0, 4.0}), Tensor({{1.0, 1.0}}), vec({0.5}));
    check(close(with_equality.Ae(), {1, 1}, 0) && close(with_equality.be(), {0.5}, 0),
          b + ": the equalities");
    // vertices
    const Polytope V(Tensor({{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}));
    check(V.dim() == 2 && V.is_v_rep() && !V.is_h_rep() && V.V().shape() == Shape{3, 2},
          b + ": vertices: form and shape");
    // in 1D only the least and the greatest vertex are kept
    const Polytope line(Tensor({{3.0}, {1.0}, {2.0}, {5.0}}));
    check(close(line.V(), {1, 5}, 0), b + ": 1D keeps the extremes");
    check(close(Polytope(Tensor({{2.0}, {2.0}})).V(), {2}, 0), b + ": 1D: equal extremes are one");
    const Polytope unbounded_line(Tensor({{-std::numeric_limits<double>::infinity()}, {1.0}}));
    check(unbounded_line.V().shape() == Shape{2, 1}, b + ": 1D: vertices may be infinite");
    // a polytope of no vertices is the empty set
    check(Polytope(Tensor::zeros({0, 3})).V().shape() == Shape{0, 3}, b + ": no vertices");
    // rows with an infinite offset hold everywhere and go; an offset -Inf is the empty set
    const double inf = std::numeric_limits<double>::infinity();
    const Polytope dropped(A, vec({1.0, inf, 3.0, 4.0}));
    check(dropped.A().shape() == Shape{3, 2} && close(dropped.b(), {1, 3, 4}, 0),
          b + ": +Inf offsets are dropped");
    const Polytope infeasible(A, vec({1.0, -inf, 3.0, 4.0}));
    check(infeasible.is_h_rep() && infeasible.is_v_rep() && infeasible.V().shape() == Shape{0, 2},
          b + ": a -Inf offset: the empty set without vertices");
    check(Polytope(A, vec({1.0, 2.0, 3.0, 4.0}), Tensor({{1.0, 1.0}}), vec({inf})).V().shape() ==
              Shape{0, 2},
          b + ": an infinite equality offset: the empty set");
    // a Set holds it as its class
    const Set via_set = P;
    check(via_set.is<Polytope>() && via_set.class_id() == ClassId::polytope,
          b + ": a Set holds it as its class");
}

/// An interval as a polytope.
void from_interval(const std::string &b) {
    const Interval I(vec({0.0, -1.0}), vec({2.0, 3.0}));
    const Polytope P(I);
    check(close(P.A(), {1, 0, 0, 1, -1, 0, 0, -1}, 0) && close(P.b(), {2, 3, 0, 1}, 0),
          b + ": the rows x <= sup, -x <= -inf");
    const double inf = std::numeric_limits<double>::infinity();
    const Polytope half(Interval(vec({0.0, -inf}), vec({inf, 3.0})));
    check(close(half.A(), {0, 1, -1, 0}, 0) && close(half.b(), {3, 0}, 0),
          b + ": unbounded sides give no row");
    check(Polytope(Interval::unbounded(2)).A().shape() == Shape{0, 2},
          b + ": an interval of R^2 is R^2");
    check(Polytope(Interval::empty(2)).V().shape() == Shape{0, 2},
          b + ": the empty interval is empty");
}

/// What the accessors refuse and what the constructors refuse.
void refusals() {
    const Tensor A({{1.0, 0.0}, {0.0, 1.0}});
    const Polytope P(A, vec({1.0, 2.0}));
    check(test::raises([&] { P.V(); }, Error::special_error), "V: only the halfspaces are held");
    const Polytope V(Tensor({{0.0, 0.0}, {1.0, 1.0}}));
    check(test::raises([&] { V.A(); }, Error::special_error), "A: only the vertices are held");
    check(test::raises([&] { V.b(); }, Error::special_error), "b: only the vertices are held");
    check(test::raises([&] { V.Ae(); }, Error::special_error), "Ae: only the vertices are held");
    check(test::raises([&] { V.be(); }, Error::special_error), "be: only the vertices are held");
    check(test::raises([&] { Polytope(A, vec({1.0})); }, Error::wrong_input_in_constructor),
          "Polytope: the rows of A and b");
    check(
        test::raises([&] { Polytope(A, Tensor({{1.0, 2.0}})); }, Error::wrong_input_in_constructor),
        "Polytope: b is a column");
    check(test::raises([&] { Polytope(A, vec({1.0, 2.0}), Tensor({{1.0, 1.0, 1.0}}), vec({0.0})); },
                       Error::wrong_input_in_constructor),
          "Polytope: the columns of A and Ae");
    // inconsistent constraint rows
    check(test::raises([&] { Polytope(A, vec({1.0, 2.0}), Tensor({{1.0, 1.0}}), vec({0.0, 1.0})); },
                       Error::wrong_input_in_constructor),
          "Polytope: the rows of Ae and be");
    check(test::raises([&] { Polytope(Tensor({{0.0}, {std::nan("")}})); },
                       Error::wrong_input_in_constructor),
          "Polytope: vertices must not be NaN");
    check(
        test::raises(
            [&] { Polytope(Tensor({{0.0, 0.0}, {std::numeric_limits<double>::infinity(), 1.0}})); },
            Error::wrong_input_in_constructor),
        "Polytope: vertices must be finite for n > 1");
    check(test::raises([&] { Polytope(Tensor::zeros({3})); }, Error::wrong_input_in_constructor),
          "Polytope: the vertices are a matrix");
    // with the checks off the same valid call builds the same set
    const Polytope on(A, vec({1.0, 2.0}));
    ChecksScope off(false);
    const Polytope same(A, vec({1.0, 2.0}));
    check(close(same.A(), on.A(), 0) && close(same.b(), on.b(), 0),
          "Polytope: the same with the checks off");
}

/// A batch of polytopes shares one batch shape.
void batches(const std::string &b) {
    const Tensor A = Tensor::ones({3, 2, 2}), bb = Tensor::ones({3, 2});
    const Polytope P(A, bb);
    check(P.dim() == 2 && P.A().shape() == Shape{3, 2, 2} && P.Ae().shape() == Shape{3, 0, 2},
          b + ": a batch of three polytopes");
    check(
        test::raises([&] { Polytope(A, Tensor::ones({2, 2})); }, Error::wrong_input_in_constructor),
        b + ": one batch shape");
    const double inf = std::numeric_limits<double>::infinity();
    check(test::raises([&] { Polytope(A, Tensor::ones({3, 2}) * inf); }, Error::not_supported),
          b + ": an infinite offset in a batch is refused");
    const Polytope V(Tensor::ones({4, 3, 2}));
    check(V.V().shape() == Shape{4, 3, 2}, b + ": a batch of vertex polytopes");
}

/// The equalities alone: no inequality rows, the batch kept, an infinite offset refused.
void equalities(const std::string &b) {
    const Polytope line = Polytope::equalities(Tensor({{1.0, 1.0}}), vec({1.0}));
    check(line.A().shape() == Shape{0, 2} && line.Ae().shape() == Shape{1, 2} &&
              line.contains(vec({0.25, 0.75})) && !line.contains(vec({0.0, 0.0})),
          b + ": the line x1 + x2 = 1");
    const Polytope all = Polytope::equalities(Tensor::zeros({0, 3}), Tensor::zeros({0}));
    check(all.dim() == 3 && all.A().shape() == Shape{0, 3}, b + ": no rows is R^3");
    const Polytope batch = Polytope::equalities(Tensor::ones({2, 1, 2}), Tensor::ones({2, 1}));
    check(batch.A().shape() == Shape{2, 0, 2}, b + ": a batch keeps its batch shape");
    const double inf = std::numeric_limits<double>::infinity();
    check(test::raises([&] { Polytope::equalities(Tensor({{1.0, 0.0}}), vec({inf})); },
                       Error::wrong_input_in_constructor),
          b + ": an infinite offset is refused");
}

/// Stated property: the halfspaces of random vertices hold the vertices, the halfspace polytope
/// spans the same interval, and a point is in one form exactly when it is in the other.
void the_forms_agree(const std::string &b) {
    cora::Rng rng(4);
    for (const int n : {2, 3}) {
        const Tensor points = test::sphere_points(rng, n, n + 4);
        const Polytope V(points);
        const Polytope::Constraints C = V.constraints();
        check(test::inside_halfspaces(points, C, 1e-9), b + ": the vertices satisfy the rows");
        const Polytope H(C.A, C.b);
        check(close(H.interval().inf(), V.interval().inf(), 1e-7) &&
                  close(H.interval().sup(), V.interval().sup(), 1e-7),
              b + ": the same interval");
        // probes in and around the set
        for (int k = 0; k < 30; ++k) {
            std::vector<double> p(static_cast<std::size_t>(n));
            rng.uniform(p.data(), p.size(), -1.2, 1.2);
            const Tensor probe = vec(p);
            check(V.contains(probe) == H.contains(probe), b + ": a probe in both forms or none");
        }
    }
}

/// The operations refuse a batch where they take a single polytope, and wrong arguments; each
/// message names the operation the user called.
void operations_refuse() {
    // a polytope (a triangle), a batch of three halfspaces and a batch of zonotopes
    const Polytope P(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), Tensor({0.0, 0.0, 1.0}));
    const Polytope B(Tensor::ones({3, 1, 2}), Tensor::ones({3, 1}));
    const Zonotope Z(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}));
    Rng rng(1);
    // a call with the checks off reaches the operation's own refusal
    const auto unchecked = [](auto f) {
        return [f] {
            const ChecksScope off(false);
            f();
        };
    };
    const Error::Id no = Error::not_supported;
    test::refuses_all({
        {"an unknown compaction unchecked", unchecked([&] { P.compact("bogus"); }),
         Error::wrong_value, "Polytope.compact"},
        {"complement of a batch", [&] { B.complement(); }, no, "Polytope.complement"},
        {"contains a batch of zonotopes", [&] { P.contains(Z); }, no, "Polytope.contains"},
        // distance of a batch, and the cases below it
        {"distance of a batch", [&] { B.distance(P); }, no, "Polytope.distance"},
        {"no constraints", [&] { Polytope::generate_random(rng, 2, 0); }, Error::wrong_value,
         "Polytope.generate_random"},
        {"is_full_dim of a batch", [&] { B.is_full_dim(); }, no, "Polytope.is_full_dim"},
        {"is_intersecting of a batch", [&] { B.is_intersecting(P); }, no,
         "Polytope.is_intersecting"},
        {"points in a batch", [&] { B.is_intersecting(Tensor({0.0, 0.0})); }, no,
         "Polytope.is_intersecting"},
        {"isequal with a matrix as the point", [&] { P.isequal(Tensor({{0.0, 0.0}})); },
         Error::dimension_mismatch, "Polytope.isequal"},
        {"isequal of a batch", [&] { B.isequal(P); }, no, "Polytope.isequal"},
        {"less_equal of a batch", [&] { B.less_equal(P); }, no, "Polytope.less_equal"},
        // plus of halfspace batches, and the cases below it
        {"plus of halfspace batches", [&] { B.plus(P); }, no, "Polytope.plus"},
        {"zonotope of a batch", [&] { B.zonotope(); }, no, "Polytope.zonotope"},
        {"project on no dimension", [&] { P.project({}); }, Error::wrong_value, "Polytope.project"},
        {"rand_point of a batch", [&] { B.rand_point(2, "standard"); }, no, "Polytope.rand_point"},
        {"set_difference of a batch", [&] { B.set_difference(P); }, no, "Polytope.set_difference"},
        {"vertices of a batch", [&] { B.vertices(); }, no, "ContSet.vertices"},
        {"zono_bundle of a batch", [&] { B.zono_bundle(); }, no, "Polytope.zono_bundle"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        constructor_forms(b);
        from_interval(b);
        batches(b);
        equalities(b);
        the_forms_agree(b);
    });
    refusals();
    operations_refuse();
    return test::finish("polytope class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
