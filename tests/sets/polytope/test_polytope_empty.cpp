// test_polytope_empty - Polytope::empty: the empty set of n dimensions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The row 0 <= -1, no vertices; nothing for n = 0.
void empty_set(const std::string &b) {
    const Polytope P = Polytope::empty(3);
    check(P.dim() == 3 && close(P.A(), {0, 0, 0}, 0) && close(P.b(), {-1}, 0),
          b + ": the row 0 <= -1");
    check(P.is_v_rep() && P.V().shape() == Shape{0, 3}, b + ": no vertices");
    check(P.Ae().shape() == Shape{0, 3}, b + ": no equalities");
    check(Polytope::empty(0).A().shape() == Shape{0, 0}, b + ": n = 0: no row");
    check(Polytope::empty(1).A().shape() == Shape{1, 1}, b + ": one row in 1D");
}

/// The empty set has no point, no center, and an empty interval.
void properties(const std::string &b) {
    const Polytope P = Polytope::empty(2);
    check(!P.contains(Tensor({{0.0, 0.0}})), b + ": it holds no point");
    check(P.center().shape() == Shape{2} && std::isnan(P.center().data()[0]),
          b + ": it has no center");
    check(P.interval().is_empty(), b + ": its interval enclosure is empty");
}

/// A zero row with a negative offset has no solution, however small the offset: below the solver's
/// tolerances only the reading of the row finds it.
void zero_rows(const std::string &b) {
    const Polytope below(Tensor({{1.0, 0.0}, {0.0, 0.0}}), Tensor({1.0, -1e-300}));
    check(below.representsa("emptySet"), b + ": 0 <= -1e-300 has no point");
    const Polytope unequal(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1}),
                           Tensor({{0.0, 0.0}}), Tensor::from_data({-1e-300}, {1}));
    check(unequal.representsa("emptySet"), b + ": 0 = -1e-300 has no point");
}

/// The empty set is bounded, also with a coordinate that no row names.
void free_columns(const std::string &b) {
    const Polytope P(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), Tensor({-1.0, -1.0}));
    check(P.is_bounded(), b + ": x1 <= -1 and -x1 <= -1 in R^2 is bounded");
    check(Polytope::empty(2).is_bounded(), b + ": Polytope::empty(2) is bounded");
    check(!Polytope(Tensor({{1.0, 0.0}}), Tensor::from_data({1.0}, {1})).is_bounded(),
          b + ": a halfspace is not");
}

/// The one point of R^0 is in a polytope unless a row excludes it.
void no_coordinates(const std::string &b) {
    const Polytope none(Tensor::zeros({1, 0}), Tensor::from_data({-1.0}, {1}));
    check(!none.contains(Tensor::zeros({0})), b + ": 0 <= -1 holds no point of R^0");
    check(close(none.contains(Tensor::zeros({2, 0})).tensor(), {0.0, 0.0}),
          b + ": nor any of two points");
    const Polytope all(Tensor::zeros({1, 0}), Tensor::from_data({1.0}, {1}));
    check(bool(all.contains(Tensor::zeros({0}))), b + ": 0 <= 1 holds it");
}

/// A negative dimension is refused; with the checks off the dimension is still valid.
void refusals() {
    check(test::raises([] { Polytope::empty(-1); }, Error::wrong_value),
          "empty: the dimension is nonnegative");
    ChecksScope off(false);
    check(Polytope::empty(2).dim() == 2, "empty: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        empty_set(b);
        properties(b);
        zero_rows(b);
        free_columns(b);
        no_coordinates(b);
    });
    refusals();
    return test::finish("polytope empty");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
