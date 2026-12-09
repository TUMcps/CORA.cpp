// test_cont_set_vertices_3d - ContSet::vertices_3d: three-dimensional sets only

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set of two dimensions is refused; an interval has eight vertices.
void only_three_dimensions() {
    const Interval I2 = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const ContSet &S2 = I2;
    check(test::raises([&] { S2.vertices_3d(); }, Error::not_supported), "two dimensions");
    const Interval I = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    const ContSet &S = I;
    check(S.vertices_3d()[0].size() == 8, "an interval has eight vertices");
    ChecksScope off(false);
    check(S.vertices_3d()[0].size() == 8, "the checks off");
}

/// The message of the refusal reads as a sentence: it names the dimension, no placeholder.
void message_names_the_set() {
    const Interval I2 = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const ContSet &S2 = I2;
    std::string text;
    try {
        (void)S2.vertices_3d();
    } catch (const Error &e) {
        text = e.message();
    }
    check(text.find("this one has 2 dimensions") != std::string::npos &&
              text.find("(&self)") == std::string::npos,
          "the message: " + text);
}

/// Through the abstract class, a zonotope gives its corners too, and the projection of a
/// four-dimensional set onto three dimensions is what the plot uses.
void through_a_projection() {
    const Zonotope Z(test::vec({0, 0, 0, 0}), Tensor({{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}));
    const Set P = Z.project({0, 1, 2});
    check(P->vertices_3d()[0].size() == 8, "a projected cube has eight corners");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    only_three_dimensions();
    message_names_the_set();
    through_a_projection();
    return test::finish("cont_set vertices_3d");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
