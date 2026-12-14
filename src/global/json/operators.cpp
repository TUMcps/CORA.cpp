// operators - an element of a JSON array, and whether two JSON values are equal
//
// See also: json, basic

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"

#include <cstddef>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

// =======================================  operator[]  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// The element of an array; out of range raises.
const Json &Json::operator[](std::size_t index) const {
    if (index >= items.size()) {
        CORA_FAIL(Error::wrong_value, "the JSON array has " + std::to_string(items.size()) +
                                          " elements, not " + std::to_string(index + 1));
    }
    return items[index];
}


// =======================================  operator==  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// Two numbers by their value, other values by their content.
bool Json::operator==(const Json &other) const {
    if (kind == Kind::number && other.kind == Kind::number) {
        return text == other.text || number() == other.number();
    }
    return kind == other.kind && boolean == other.boolean && text == other.text &&
           items == other.items && members == other.members;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
