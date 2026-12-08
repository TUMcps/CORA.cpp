// test_con_zonotope_display - ConZonotope::display: the text that describes the set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger
// CORA: contSet/@conZonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const ConZonotope cz(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}), Tensor({{1.0, 1.0}}),
                         vec({0.5}));
    const std::string text = cz.display();
    check(text.find("constrained zonotope") != std::string::npos, "display: the class");
    check(text.find("dimension: 2") != std::string::npos, "display: the dimension");
    check(text.find("generators (2)") != std::string::npos, "display: the generators");
    check(text.find("constraint matrix A (1 rows)") != std::string::npos,
          "display: the constraints");
    std::ostringstream out;
    out << cz;
    check(out.str() == text, "display: operator<< prints the same text");
    const ConZonotope batch(Tensor::zeros({2, 2}), Tensor::ones({2, 2, 3}).matrix_transpose());
    check(batch.display().find("batch of shape") != std::string::npos, "display: a batch: shapes");
    // display takes no input; with the checks off the text is the same
    ChecksScope off(false);
    check(cz.display() == text, "display: the same with the checks off");
    return test::finish("con_zonotope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
