// test_interval_vertices - interval vertices: the four corners of a planar interval

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void vertices_are_the_corners(const std::string &b) {
    const Interval I(test::vec({-1, 2}), test::vec({1, 5}));
    const std::vector<Outline> V = I.vertices();
    const Outline want = {{-1, 2}, {1, 2}, {1, 5}, {-1, 5}};
    check(V.size() == 1 && V[0] == want, b + ": lower left, lower right, upper right, upper left");
}

void vertices_need_a_planar_box(const std::string &b) {
    const Interval I(test::vec({0, 0, 0}), test::vec({1, 1, 1}));
    check(test::throws([&] { I.vertices(); }), b + ": three dimensions have no polygon");
}

/// A set of three dimensions is refused; with the checks off the polygon is the same.
void checks_and_their_switch() {
    const Interval S3 = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    check(test::raises([&] { S3.vertices(); }, Error::not_supported), "vertices: three dimensions");
    const Interval S = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const std::size_t on = S.vertices()[0].size();
    ChecksScope off(false);
    check(S.vertices()[0].size() == on, "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_are_the_corners(b);
        vertices_need_a_planar_box(b);
    });
    checks_and_their_switch();
    return test::finish("interval vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
