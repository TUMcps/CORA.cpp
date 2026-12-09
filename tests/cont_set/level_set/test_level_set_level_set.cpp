// test_level_set_level_set - LevelSet: the constructor, the dimension, the constraints

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/levelSet.m
// CORA: contSet/@levelSet/dim.m
// CORA: contSet/@levelSet/empty.m
// CORA: contSet/@levelSet/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "level_set_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the unit circle: f(0, 0) = -1, f(1, 0) = 0, f(2, 0) = 3
        const LevelSet ls(test::circle(0, 0, 1), 2, CompOp::eq);
        check(ls.dim() == 2 && ls.num_equations() == 1, b + ": dimension and constraints");
        const Tensor pts = Tensor::from_data({0, 0, 1, 0, 2, 0}, {3, 2});
        check(close(ls.fun_han(pts), {-1.0, 0.0, 3.0}), b + ": fun_han at points");
        // the gradient (2x, 2y) of the first constraint
        check(close(ls.gradient(0, 0).eval({3.0, 4.0}), 6.0) &&
                  close(ls.gradient(0, 1).eval({3.0, 4.0}), 8.0),
              b + ": the partial derivatives");
        // the interval [0, 1] x [0, 1] has f in [-1, 1]
        const Interval F = ls.fun_han(test::box({0, 0}, {1, 1}));
        check(close(F.inf(), {-1.0}) && close(F.sup(), {1.0}), b + ": fun_han over an interval");
        // empty and Inf: 1 <= 0 and -1 <= 0
        check(close(LevelSet::empty(2).fun_han(pts), {1.0, 1.0, 1.0}), b + ": the empty set");
        check(close(LevelSet::inf(2).fun_han(pts), {-1.0, -1.0, -1.0}), b + ": the whole space");
    });
    check(test::raises([] { LevelSet({}, 2, std::vector<CompOp>{}); },
                       Error::wrong_input_in_constructor),
          "LevelSet: no constraint");
    check(test::raises([] { LevelSet({Expr::var(0)}, 1, {CompOp::le, CompOp::eq}); },
                       Error::wrong_input_in_constructor),
          "LevelSet: a comparison per constraint");
    check(test::raises([] { LevelSet(Expr::var(2), 2, CompOp::le); },
                       Error::wrong_input_in_constructor),
          "LevelSet: a state beyond the dimension");
    // wrong inputs are refused
    const LevelSet ls(test::circle(0, 0, 1), 2, CompOp::eq);
    check(test::raises([&] { ls.fun_han(Tensor::zeros({1, 3})); }, Error::dimension_mismatch),
          "fun_han: rows");
    check(test::raises([&] { ls.fun_han(test::box({0, 0, 0}, {1, 1, 1})); },
                       Error::dimension_mismatch, "fun_han: the interval"),
          "fun_han: an interval of another dimension");
    check(test::raises([&] { ls.gradient(1, 0); }, Error::wrong_value), "gradient: index");
    ChecksScope off(false);
    check(ls.fun_han(Tensor::zeros({1, 2})).data()[0] == -1.0, "fun_han: valid with checks off");
    return test::finish("level_set level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
