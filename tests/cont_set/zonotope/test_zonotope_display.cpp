// test_zonotope_display - zonotope display: the text that describes a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_text_names_dimension_center_and_generators(const std::string &b) {
    const Zonotope Z(Tensor({-1.0, 0.0}), Tensor({{0.01, 0.0}, {0.0, 0.01}}));
    const std::string text = Z.display();
    check(text.find("zonotope") == 0, b + ": it starts with the class");
    check(text.find("- dimension: 2") != std::string::npos, b + ": the dimension");
    check(text.find("- center:") != std::string::npos && text.find("-1") != std::string::npos,
          b + ": the center");
    check(text.find("- generators (2):") != std::string::npos &&
              text.find("0.01") != std::string::npos,
          b + ": the generators");
    std::ostringstream out;
    out << Z;
    check(out.str() == text, b + ": the stream operator prints the same");
}

void a_batch_is_described_by_its_shape(const std::string &b) {
    if (b == "eigen") {
        return; // Eigen has no batches
    }
    const Zonotope Z(Tensor({1.0, 0.0}), Tensor::eye(2));
    const Zonotope batch = Zonotope::stack({Z, Z, Z});
    check(batch.display().find("batch of shape (3, 2, 1)") != std::string::npos,
          b + ": the batch shape is shown");
}

/// display takes no input to check; with the checks off the text is the same.
void checks_and_their_switch() {
    const Zonotope S = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, "display: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_text_names_dimension_center_and_generators(b);
        a_batch_is_described_by_its_shape(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
