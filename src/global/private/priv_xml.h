// priv_xml - reading XML files: elements with their lines, and errors that name the place
//
// Read are elements, attributes, text, comments, CDATA sections, processing instructions, the five
// named entities and character references; a document type is refused.
//
// See also: priv_xml.cpp

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA uses the XML reader of MATLAB.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"

#include <string>
#include <utility>
#include <vector>

namespace cora {
// The file ----------------------------------------------------------------------------------------

/// A line of a file.
struct Place {
    std::string file;
    int line = 1;
};

/// Raises the error `id` about a place, "file:line: message".
[[noreturn]] void priv_fail(Error::Id id, const Place &place, const std::string &message);

/// Warns about a place, "file:line: message".
void priv_warn(Warning::Id id, const Place &place, const std::string &message);

/// The whole text of a file.
std::string priv_read_file(const std::string &file);

/// A text of the file and the line on which it starts.
struct Text {
    std::string text;
    Place place;
};

/// An element of an XML file: its attributes, its elements and its text.
struct XmlNode {
    std::string name;
    Place place;
    std::vector<std::pair<std::string, std::string>> attributes;
    std::vector<XmlNode> children;
    Text text;

    /// The attribute, or nullptr.
    const std::string *find(const std::string &attribute) const;
    /// The attribute; a missing one is an error.
    const std::string &at(const std::string &attribute) const;
    /// The text of the first element `child`; empty without one.
    Text text_of(const std::string &child) const;
};

/// The root element of an XML file.
XmlNode priv_read_xml(const std::string &file);
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
