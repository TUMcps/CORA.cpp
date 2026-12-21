// test_linear_reset_evaluate - LinearReset: its constructor and the image of sets and points
//
// A reset map applied to an interval, to a bundle and to points, by hand; the refused inputs.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/linearReset.m
// CORA: hybridDynamics/@linearReset/evaluate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The reset (x, v) -> (x, -0.5 v) + (1, 0) of the interval [0, 1] x [2, 4]: [1, 2] x [-2, -1].
void box_by_hand(const std::string &b) {
    const LinearReset reset(Tensor({{1.0, 0.0}, {0.0, -0.5}}), std::nullopt, vec({1.0, 0.0}));
    const Zonotope box = Interval(vec({0.0, 2.0}), vec({1.0, 4.0})).zonotope();
    const Interval I = reset.evaluate(box)->interval();
    check(close(I.inf(), {1, -2}) && close(I.sup(), {2, -1}), b + ": the image of the interval");
    // the input enters through B only
    const LinearReset input(Tensor::eye(2), Tensor({{1.0}, {0.0}}));
    const Zonotope U(vec({0.0}), Tensor({{1.0}}));
    const Interval J = input.evaluate(box, U)->interval();
    check(close(J.inf(), {-1, 2}) && close(J.sup(), {2, 4}), b + ": with the input set");
    check(close(reset.evaluate(box, U)->interval().sup(), {2, -1}), b + ": no B, no input");
    // a bundle maps zonotope by zonotope; points row by row
    const ZonoBundle bundle({box, Zonotope(vec({0.5, 3.0}), Tensor({{1.0, 1.0}}))});
    const Set image = reset.evaluate(bundle);
    check(image.is<ZonoBundle>() && image.as<ZonoBundle>().parallel_sets() == 2,
          b + ": a bundle stays a bundle");
    const Tensor x = reset.evaluate(Tensor({{0.0, 2.0}, {1.0, 4.0}}));
    check(close(x, {1, -1, 2, -2}), b + ": two points");
    check(reset.pre_state_dim() == 2 && reset.post_state_dim() == 2 && reset.input_dim() == 0 &&
              input.input_dim() == 1,
          b + ": the dimensions");
}

/// Wrong shapes and classes are refused; with the checks off the image is the same.
void checks_and_their_switch() {
    // the constructor: A a matrix, B and c of its rows
    check(test::raises([] { LinearReset(Tensor::zeros({2})); }, Error::wrong_input_in_constructor),
          "constructor: A must be a matrix");
    check(test::raises([] { LinearReset(Tensor::eye(2), Tensor::eye(3)); },
                       Error::wrong_input_in_constructor),
          "constructor: B with the rows of A");
    check(test::raises([] { LinearReset(Tensor::eye(2), std::nullopt, vec({1.0})); },
                       Error::wrong_input_in_constructor),
          "constructor: c with the rows of A");
    // evaluate: zonotopes and points of the pre-state dimension
    const LinearReset reset(Tensor::eye(2));
    check(test::raises([&] { reset.evaluate(Zonotope(vec({1.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "evaluate: the dimension of the set");
    check(test::raises([&] { reset.evaluate(Interval(vec({0.0, 0.0}), vec({1.0, 1.0}))); },
                       Error::not_supported),
          "evaluate: an interval is not a zonotope");
    check(test::raises([&] { reset.evaluate(Tensor({1.0, 2.0, 3.0})); }, Error::dimension_mismatch),
          "evaluate: points are columns");
    const Zonotope Z(vec({1.0, 2.0}), Tensor::eye(2));
    const Tensor on = reset.evaluate(Z)->center();
    ChecksScope off(false);
    check(close(reset.evaluate(Z)->center(), on, 0), "evaluate: the same with the checks off");
}

/// A polynomial zonotope maps with its input set and offset: the image encloses A x + B u + c of
/// sampled points and inputs; an input set of the wrong dimension and inputs of the wrong width are
/// refused.
void polynomial_zonotope_with_input() {
    const LinearReset reset(Tensor({{1.0, 0.5}, {0.0, -0.5}}), Tensor({{1.0}, {2.0}}),
                            vec({0.25, -1.0}));
    const PolyZonotope X(Zonotope(vec({1.0, 2.0}), Tensor({{0.5, 0.0}, {0.0, 0.25}})));
    const Zonotope U(vec({0.5}), Tensor({{0.25}}));
    const Set image = reset.evaluate(X, U);
    Rng rng(3);
    const Tensor P = X.rand_point(40, rng), V = U.rand_point(40, rng);
    check(image->interval().contains(reset.evaluate(P, V), "exact", 1e-9).all(),
          "evaluate: the box of the image of a polynomial zonotope holds A x + B u + c");
    check(test::raises([&] { reset.evaluate(X, Zonotope(vec({0.0, 0.0}), Tensor::eye(2))); },
                       Error::dimension_mismatch),
          "evaluate: an input set of the wrong dimension");
    check(
        test::raises([&] { reset.evaluate(P, Tensor::zeros({40, 3})); }, Error::dimension_mismatch),
        "evaluate: inputs of the wrong width");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { box_by_hand(b); });
    checks_and_their_switch();
    polynomial_zonotope_with_input();
    return test::finish("linear_reset evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
