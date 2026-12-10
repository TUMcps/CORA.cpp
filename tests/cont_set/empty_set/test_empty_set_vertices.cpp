// test_empty_set_vertices - EmptySet vertices: none

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_empty_set_has_no_vertex(const std::string &b) {
    check(EmptySet(2).vertices().shape() == Shape{0, 2}, b + ": no vertex, (0, 2)");
    check(EmptySet(3).vertices().shape() == Shape{0, 3}, b + ": no vertex, (0, 3)");
}

/// Plotting needs project, interval and vertices: the empty set draws nothing.
void the_empty_set_plots_as_nothing(const std::string &b) {
    for (const std::vector<int64_t> &dims : {std::vector<int64_t>{0}, {0, 1}, {0, 1, 2}}) {
        Figure fig;
        plot(fig, EmptySet(3), dims);
        std::size_t polygons = 0;
        for (const Figure::Layer &l : fig.layers()) {
            polygons += l.polygons.size();
        }
        check(polygons == 0, b + ": nothing drawn in " + std::to_string(dims.size()) + "-D");
        check(!fig.svg().empty() && !fig.tikz().empty(), b + ": the writers still work");
    }
}

/// A set of dimension zero has no vertex list; with the checks off the result is the same.
void checks_and_their_switch() {
    check(test::raises([] { EmptySet(0).vertices(); }, Error::not_supported),
          "vertices: dimension zero");
    ChecksScope off(false);
    check(EmptySet(2).vertices().numel() == 0, "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_empty_set_has_no_vertex(b);
        the_empty_set_plots_as_nothing(b);
    });
    checks_and_their_switch();
    return test::finish("empty_set vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
