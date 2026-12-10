// test_cont_set_vertices - ContSet::vertices: sets of vectors in any dimension, matrices refused

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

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

/// A matrix set is refused; an interval has 2^n vertices in any dimension.
void any_dimension_of_vectors() {
    const Interval M =
        Interval::matrix(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{1.0, 1.0}, {1.0, 1.0}}));
    const ContSet &SM = M;
    check(test::raises([&] { SM.vertices(); }, Error::not_supported), "a matrix set");
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    const ContSet &S = I;
    check(S.vertices().shape() == Shape{4, 2}, "an interval has four vertices");
    const Interval I3 = Interval(test::vec({0, -1, 0}), test::vec({1, 1, 2}));
    const ContSet &S3 = I3;
    check(S3.vertices().shape() == Shape{8, 3}, "an interval in space has eight vertices");
    ChecksScope off(false);
    check(S.vertices().shape() == Shape{4, 2}, "the checks off");
}

/// The message of the refusal reads as a sentence: it names the dimension, no placeholder.
void message_names_the_set() {
    const Interval M =
        Interval::matrix(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{1.0, 1.0}, {1.0, 1.0}}));
    const ContSet &SM = M;
    std::string text;
    try {
        (void)SM.vertices();
    } catch (const Error &e) {
        text = e.message();
    }
    check(text.find("holds matrices") != std::string::npos &&
              text.find("(&self)") == std::string::npos,
          "the message: " + text);
}

/// Through the abstract class, the projection of a four-dimensional zonotope onto three
/// dimensions gives its corners, which the plot uses.
void through_a_projection() {
    const Zonotope Z(test::vec({0, 0, 0, 0}), Tensor({{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}));
    const Set P = Z.project({0, 1, 2});
    check(P->vertices().size(-2) == 8, "a projected cube has eight corners");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    any_dimension_of_vectors();
    message_names_the_set();
    through_a_projection();
    return test::finish("cont_set vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
