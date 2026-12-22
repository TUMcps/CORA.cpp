// test_global_branches - small refusals and edge cases of the global classes
//
// diag needs a column, a vector norm of an order that is none of the known ones is refused, an
// expression matrix without rows or columns is an empty matrix of the state's backend, a constant
// without a state to follow is a 1 x 1 tensor, and the default of the checks is set by a function.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/lean.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/geometry.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_constant.h"
#include "global/sphere.h"
#include "global/tensor/derived.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// diag puts a column on the diagonal, and refuses what is no column.
void diag_needs_a_column() {
    const Tensor column = Tensor::from_data({1.0, 2.0, 3.0}, {3, 1});
    check(
        test::close(column.diag(), Tensor({{1.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 3.0}}), 0),
        "diag of a column");
    check(
        raises([&] { (void)Tensor::from_data({1.0, 2.0}, {2}).diag(); }, Error::dimension_mismatch),
        "diag of a vector");
    check(raises([&] { (void)Tensor::zeros({2, 2}).diag(); }, Error::dimension_mismatch),
          "diag of a matrix of two columns");
}

/// The norms by their order are the sums by their definitions; an order that is none is refused.
void vector_norms() {
    const Tensor x = Tensor::from_data({3.0, -4.0}, {2});
    check(test::close(derived::vector_norm(x, Tensor::Norm::one, 0, false),
                      Tensor::from_data({7.0}, {}), 1e-15),
          "the 1-norm");
    check(test::close(derived::vector_norm(x, Tensor::Norm::inf, 0, false),
                      Tensor::from_data({4.0}, {}), 1e-15),
          "the largest entry");
    check(test::close(derived::vector_norm(x, Tensor::Norm::two, 0, false),
                      Tensor::from_data({5.0}, {}), 1e-15),
          "the 2-norm");
    check(raises([&] { (void)derived::vector_norm(x, static_cast<Tensor::Norm>(99), 0, false); },
                 Error::wrong_value),
          "an order that is none of the known ones");
}

/// An expression matrix without rows or columns is an empty matrix; a constant without a state is
/// 1 x 1.
void empty_matrices_and_constants() {
    const Tensor like = Tensor::from_data({1.0, 2.0}, {2, 1});
    for (const auto &[rows, cols] : {std::pair<int64_t, int64_t>{0, 3}, {3, 0}}) {
        const Tensor M = tensor::Expr::eval_matrix({}, 0, rows, cols, {like}, like);
        check(M.shape() == std::vector<int64_t>({rows, cols}), "an empty expression matrix");
    }
    const Tensor c = tensor::priv_constant(Tensor(), 2.5);
    check(c.shape() == std::vector<int64_t>({1, 1}) && c.item() == 2.5,
          "a constant without a state");
    const Tensor d = tensor::priv_constant(like, 2.5);
    check(d.shape() == like.shape() && test::close(d, like.full_like(like.shape(), 2.5), 0),
          "a constant of the shape of the state");
}

/// is_lean says whether a tensor is of the lean backend, certifies whether its verdicts certify.
void lean_tensors() {
    Tensor on_lean;
    {
        const BackendScope lean("lean");
        on_lean = Tensor::from_data({1.0, 2.0}, {2});
        check(is_lean(on_lean), "a tensor made under the lean backend is lean");
        check(certifies(on_lean), "its verdicts are certificates");
    }
    check(!is_lean(Tensor::from_data({1.0, 2.0}, {2})), "a tensor of the default backend is not");
    check(!certifies(Tensor::from_data({1.0, 2.0}, {2})), "nor do its verdicts certify");
}

/// The default of the checks is set by a function, and a scope wins over it.
void checks_default() {
    const bool before = checks_enabled();
    set_checks_enabled(false);
    check(!checks_enabled(), "the default is off");
    {
        ChecksScope on(true);
        check(checks_enabled(), "a scope wins over the default");
    }
    set_checks_enabled(true);
    check(checks_enabled(), "the default is on");
    set_checks_enabled(before);
}

/// The generators of a zonotope that contains the unit ball: its support function along every
/// direction is at least 1, and the points of the sphere are on it.
void unit_ball_zonotope() {
    for (const Point3 &p : unit_sphere_points(20)) {
        check(std::abs(norm(p) - 1.0) < 1e-12, "a point of the sphere has the norm 1");
    }
    Rng rng(9);
    for (const int count : {3, 6, 12}) {
        const std::vector<Point3> g = unit_ball_generators(count);
        double least = 1e300;
        for (int k = 0; k < 400; ++k) {
            const std::vector<double> d = test::random_direction(rng, 3);
            const double length = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            double support = 0;
            for (const Point3 &generator : g) {
                support += std::abs(dot(generator, Point3{d[0], d[1], d[2]})) / length;
            }
            least = std::min(least, support);
        }
        check(least >= 1.0 - 1e-9, "the zonotope holds the unit ball");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    diag_needs_a_column();
    vector_norms();
    empty_matrices_and_constants();
    checks_default();
    lean_tensors();
    unit_ball_zonotope();
    return test::finish("global branches");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
