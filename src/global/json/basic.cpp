// basic - the small functions of Json: building arrays and objects, reading members and numbers
//
// See also: json, parse, dump

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ==========================================  push  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

/// Appends to an array.
Json &Json::push(Json v) {
    items.push_back(std::move(v));
    return *this;
}


// ===========================================  set  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// Replaces the value of a member, or appends the member.
Json &Json::set(const std::string &key, Json v) {
    const auto named = [&](const auto &m) { return m.first == key; };
    auto it = std::find_if(members.begin(), members.end(), named);
    (it == members.end() ? members.emplace_back(key, Json()).second : it->second) = std::move(v);
    return *this;
}


// ==========================================  find  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

/// The member of a key, or nullptr.
const Json *Json::find(const std::string &key) const {
    const auto named = [&](const auto &m) { return m.first == key; };
    auto it = std::find_if(members.begin(), members.end(), named);
    return it == members.end() ? nullptr : &it->second;
}


// ===========================================  at  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

/// The member of a key; a missing one raises.
const Json &Json::at(const std::string &key) const {
    const Json *j = find(key);
    if (j == nullptr) {
        CORA_FAIL(Error::wrong_value, "the JSON object has no member '" + key + "'");
    }
    return *j;
}


// ==========================================  size  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number of elements or members.
std::size_t Json::size() const {
    return kind == Kind::array ? items.size() : kind == Kind::object ? members.size() : 0;
}


// =========================================  number  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number as a double.
double Json::number() const {
    if (kind != Kind::number) {
        CORA_FAIL(Error::wrong_value, "the JSON value is no number");
    }
    return std::strtod(text.c_str(), nullptr);
}


// =========================================  integer  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number as an integer, truncated.
int64_t Json::integer() const { return static_cast<int64_t>(number()); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
