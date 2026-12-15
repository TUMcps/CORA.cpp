// test_con_poly_zono_quad_map - ConPolyZono quad_map: the image under a quadratic map
//
// The image of the points of the known set lies in the interval of the mapped set, which keeps the
// constraints; a set without dependent generators keeps its constraint on its factor.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/quadMap.m
// PROPERTY: contSet/@conPolyZono/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 27 random points of test::cpz::known(): a1 in [0.2, 1], a2 = 2 a1 - 1.4, b in {-1, 0, 1}.
Tensor aux_points(const ConPolyZono &S) {
    Rng rng(4);
    std::vector<double> rows;
    for (int i = 0; i <= 8; ++i) {
        const double a1 = rng.uniform(0.2, 1.0);
        for (const double b : {-1.0, 0.0, 1.0}) {
            const std::vector<double> x = test::cpz::point(S, {a1, 2.0 * a1 - 1.4}, {b});
            rows.insert(rows.end(), x.begin(), x.end());
        }
    }
    return Tensor::from_data(rows, {int64_t(rows.size() / 2), 2});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ConPolyZono S = test::cpz::known();
        const Tensor Q = Tensor::from_data({1.0, 0.5, 0.5, -1.0}, {2, 2});
        const ConPolyZono R = S.quad_map({Q});
        check(R.dim() == 1 && R.A().shape()[0] == 1, b + ": one coordinate, the constraint kept");
        const std::vector<double> x = aux_points(S).data();
        bool all = true;
        for (std::size_t k = 0; k < x.size(); k += 2) {
            const double z = x[k] * x[k] + x[k] * x[k + 1] - x[k + 1] * x[k + 1];
            all = all && test::cpz::in_box(R, {z});
        }
        check(all, b + ": the image in the enclosure");
        // no dependent generator: the constraint stays on factor 1
        const ConPolyZono Z(test::vec({1.0, 0.0}), Tensor::zeros({0, 2}), {}, Tensor::ones({1, 1}),
                            test::vec({0.5}), {{1}}, Tensor::from_data({1.0, 0.0}, {1, 2}), {1});
        const ConPolyZono W = Z.quad_map({Q});
        check(!W.ids().empty() && W.ids()[0] == 1 && W.A().shape()[0] == 1 && W.dim() == 1,
              b + ": the constraint on its factor");
        check(test::raises([&] { S.quad_map({}); }, Error::wrong_value), b + ": no matrix");
        check(test::raises([&] { S.quad_map({Tensor::eye(3)}); }, Error::dimension_mismatch),
              b + ": a wrong shape");
    });
    const ConPolyZono S = test::cpz::known();
    ChecksScope off(false);
    check(S.quad_map({Tensor::eye(2)}).dim() == 1, "quad_map: checks off");
    return test::finish("con_poly_zono quad_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
