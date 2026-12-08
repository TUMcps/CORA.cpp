// display - the text that shows a zonotope bundle
//
// The text names the set, gives the dimension and the number of members, and shows every member
// indented as Zonotope::display shows it.
//
// Syntax:
//           text = bundle.display();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//
// Outputs:
//           text - the lines "zonotope bundle", "- dimension", "- zonotopes" and each member
//
// See also: Zonotope::display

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
