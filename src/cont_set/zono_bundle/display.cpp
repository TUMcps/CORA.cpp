// display - the text that describes a zonotope bundle, as CORA's zonoBundle.display
//
// Syntax:
//           std::string text = bundle.display();
//           std::cout << bundle;
//
// Inputs:
//           -
//
// Outputs:
//           text - the dimension, the number of members and every member as Zonotope::display
//
// See also: Zonotope::display, src/global/format.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstddef>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text of a member indented under its number.
std::string aux_member_text(const Zonotope &Z, std::size_t i) {
    std::string text = "- zonotope " + std::to_string(i + 1) + ":\n";
    const std::string member = Z.display();
    for (std::size_t start = 0; start < member.size();) {
        const std::size_t end = member.find('\n', start);
        text += "    " + member.substr(start, end - start) + "\n";
        start = end == std::string::npos ? member.size() : end + 1;
    }
    return text;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string ZonoBundle::display_impl() const {
    // 1. the header
    std::string text = "zonotope bundle\n";
    // 2. the dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. the number of members
    text += "- zonotopes: " + std::to_string(parallel_sets()) + "\n";
    // 4. the member's own text, indented under its number
    for (std::size_t i = 0; i < Z_.size(); ++i) {
        text += aux_member_text(Z_[i], i);
    }
    // 5. the text
    return text;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
