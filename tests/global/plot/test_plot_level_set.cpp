// test_plot_level_set - the contour plot of a level set

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@levelSet/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using tensor::Expr;

/// x1^2 + x2^2 - 4 with the comparison op.
LevelSet disc(CompOp op) {
    return {Expr::var(0) * Expr::var(0) + Expr::var(1) * Expr::var(1) - 4.0, 2, op};
}

/// The figure of L with the limits [-3, 3].
Figure drawn(const LevelSet &L) {
    Figure fig;
    fig.xlim = std::array<double, 2>{-3.0, 3.0};
    fig.ylim = std::array<double, 2>{-3.0, 3.0};
    plot(fig, L);
    return fig;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    double total = 0;
    const Figure filled = drawn(disc(CompOp::le));
    for (const Outline &p : filled.layers()[0].polygons) {
        total += area(p);
    }
    check(std::abs(total - 4 * 3.14159265358979) < 0.05, "the area of the disc");
    const Figure circle = drawn(disc(CompOp::eq));
    bool near = !circle.layers()[0].polygons.empty();
    for (const Outline &s : circle.layers()[0].polygons) {
        for (const Point &p : s) {
            near = near && std::abs(std::hypot(p[0], p[1]) - 2.0) < 0.01;
        }
    }
    check(near, "the circle lies on the radius 2");
    Figure fig;
    plot(fig, disc(CompOp::le));
    check(fig.xlim && (*fig.xlim)[1] == 10.0, "the default limits");
    check(test::raises([] { drawn(LevelSet(Expr::var(0), 3, CompOp::le)); }, Error::not_supported),
          "a level set in space");
    ChecksScope off(false);
    check(!drawn(disc(CompOp::lt)).layers().empty(), "with the checks off");
    return test::finish("plot level set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
