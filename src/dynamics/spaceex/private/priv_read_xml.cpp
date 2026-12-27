// priv_read_xml - the elements of an XML file, as far as SpaceEx models need XML
//
// Read are elements, attributes, text, comments, CDATA sections, processing instructions, the five
// named entities and character references. A document type (the way to external entities) is
// refused, and so are elements nested deeper than 64. Every element keeps its line.
//
// Raises Error::file_not_found for a missing file; Error::converter_issue with the file and the
// line for a text that is no XML; Error::not_supported for a document type.
//
// Syntax:
//           root = priv_read_xml(file);
//
// Inputs:
//           file - the path of the file, any string; the ending .xml may be left out
//
// Outputs:
//           root - the root element
//
// See also: priv_templates

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Wouter Falkena
// CORA: converter/spaceex2cora/phase1/step1/xml2struct.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Characters --------------------------------------------------------------------------------------

/// How deep elements may be nested.
constexpr int kMaxDepth = 64;

/// The text of a file, read from front to back.
class Reader {
  public:
    Reader(std::string file, std::string text) : text_(std::move(text)), place_{std::move(file)} {}

    /// Whether the text is read to its end.
    bool done() const { return at_ >= text_.size(); }

    /// The next character, 0 at the end.
    char peek() const { return done() ? '\0' : text_[at_]; }

    /// Whether the text goes on with `s`.
    bool ahead(const std::string &s) const { return text_.compare(at_, s.size(), s) == 0; }

    /// The place of the next character.
    const Place &place() const { return place_; }

    /// Takes one character.
    char take() {
        const char c = peek();
        place_.line += c == '\n' ? 1 : 0;
        ++at_;
        return c;
    }

    /// Takes the text up to `end` and `end` itself; `what` names it in the error if none comes.
    std::string take_until(const std::string &end, const std::string &what) {
        const Place start = place_;
        const std::size_t stop = text_.find(end, at_);
        if (stop == std::string::npos) {
            priv_fail(Error::converter_issue, start,
                      what + " is not closed: '" + end + "' is missing");
        }
        std::string out = text_.substr(at_, stop - at_);
        place_.line += int(std::count(out.begin(), out.end(), '\n'));
        at_ = stop + end.size();
        return out;
    }

    /// Takes the white space.
    void skip_space() {
        while (!done() && std::isspace(static_cast<unsigned char>(peek())) != 0) {
            take();
        }
    }

    /// Takes the name of an element or an attribute.
    std::string take_name() {
        std::string name;
        while (!done() && (std::isalnum(static_cast<unsigned char>(peek())) != 0 ||
                           std::string("_-.:").find(peek()) != std::string::npos ||
                           static_cast<unsigned char>(peek()) >= 128)) {
            name += take();
        }
        if (name.empty()) {
            priv_fail(Error::converter_issue, place_,
                      done() ? std::string("the file ends inside an element")
                             : std::string("a name is expected, got '") + peek() + "'");
        }
        return name;
    }

  private:
    std::string text_;
    std::size_t at_ = 0;
    Place place_;
};

/// The bytes of a character in UTF-8.
std::string aux_utf8(unsigned long code) {
    const auto byte = [](unsigned long b) { return char(static_cast<unsigned char>(b)); };
    const auto tail = [&](int shift) { return byte(0x80UL | ((code >> shift) & 0x3FUL)); };
    if (code < 0x80UL) {
        return {byte(code)};
    }
    if (code < 0x800UL) {
        return {byte(0xC0UL | (code >> 6)), tail(0)};
    }
    if (code < 0x10000UL) {
        return {byte(0xE0UL | (code >> 12)), tail(6), tail(0)};
    }
    return {byte(0xF0UL | (code >> 18)), tail(12), tail(6), tail(0)};
}

/// The character that the entity &name; stands for.
std::string aux_entity(const std::string &name, const Place &place) {
    static const std::pair<const char *, const char *> known[] = {
        {"lt", "<"}, {"gt", ">"}, {"amp", "&"}, {"quot", "\""}, {"apos", "'"}};
    for (const auto &[entity, text] : known) {
        if (name == entity) {
            return text;
        }
    }
    // a character by its number, decimal or after an x hexadecimal
    if (name.size() > 1 && name.size() < 10 && name[0] == '#') {
        const bool hex = name[1] == 'x';
        const std::string digits = name.substr(hex ? 2 : 1);
        const char *allowed = hex ? "0123456789abcdefABCDEF" : "0123456789";
        if (!digits.empty() && digits.find_first_not_of(allowed) == std::string::npos) {
            const unsigned long code = std::stoul(digits, nullptr, hex ? 16 : 10);
            if (code > 0 && code < 0x110000UL) {
                return aux_utf8(code);
            }
        }
    }
    priv_fail(Error::converter_issue, place,
              "unknown entity '&" + name.substr(0, 20) +
                  ";': known are &lt; &gt; &amp; &quot; "
                  "&apos; and character numbers");
}

/// The next character of a text, an entity replaced.
std::string aux_character(Reader &in) {
    const Place place = in.place();
    if (in.peek() != '&') {
        return {in.take()};
    }
    in.take();
    std::string name;
    while (std::isalnum(static_cast<unsigned char>(in.peek())) != 0 || in.peek() == '#') {
        name += in.take();
    }
    if (name.empty() || in.peek() != ';') {
        priv_fail(Error::converter_issue, place, "a single '&' must be written as &amp;");
    }
    in.take();
    return aux_entity(name, place);
}


// Elements ----------------------------------------------------------------------------------------

/// Takes a comment, a processing instruction or white space; false if there is none.
bool aux_skip(Reader &in) {
    if (in.ahead("<!--")) {
        in.take_until("-->", "the comment");
        return true;
    }
    if (in.ahead("<?")) {
        in.take_until("?>", "the processing instruction");
        return true;
    }
    if (in.ahead("<!DOCTYPE")) {
        priv_fail(Error::not_supported, in.place(),
                  "a document type (<!DOCTYPE ...>) is not read: remove it, SpaceEx writes none");
    }
    return false;
}

/// The attributes of an element, up to its '>' or '/>'.
void aux_attributes(Reader &in, XmlNode &node) {
    for (in.skip_space(); in.peek() != '>' && !in.ahead("/>"); in.skip_space()) {
        const Place place = in.place();
        const std::string name = in.take_name();
        // name = "value" or name = 'value'
        in.skip_space();
        const char equal = in.take();
        in.skip_space();
        const char quote = in.take();
        if (equal != '=' || (quote != '"' && quote != '\'')) {
            priv_fail(Error::converter_issue, place,
                      "the attribute '" + name + "' of <" + node.name +
                          "> needs a value in quotes");
        }
        if (node.find(name) != nullptr) {
            priv_fail(Error::converter_issue, place,
                      "<" + node.name + "> has the attribute '" + name + "' twice");
        }
        std::string value;
        while (!in.done() && in.peek() != quote) {
            value += aux_character(in);
        }
        if (in.done()) {
            priv_fail(Error::converter_issue, place,
                      "the value of the attribute '" + name + "' is not closed");
        }
        in.take();
        node.attributes.emplace_back(name, std::move(value));
    }
}

/// The element at the '<' of its start tag.
XmlNode aux_element(Reader &in, int depth) {
    XmlNode node;
    node.place = in.place();
    if (depth > kMaxDepth) {
        priv_fail(Error::converter_issue, node.place,
                  "elements are nested deeper than " + std::to_string(kMaxDepth));
    }
    // the start tag
    in.take();
    node.name = in.take_name();
    aux_attributes(in, node);
    node.text.place = in.place();
    if (in.peek() == '/') {
        in.take_until(">", "<" + node.name);
        return node;
    }
    in.take();
    // the content up to the end tag; the text starts at its first character
    while (!in.ahead("</")) {
        if (in.done()) {
            priv_fail(Error::converter_issue, node.place, "<" + node.name + "> is not closed");
        }
        if (in.ahead("<![CDATA[")) {
            in.take_until("[", "the CDATA section");
            in.take_until("[", "the CDATA section");
            node.text.text += in.take_until("]]>", "the CDATA section");
        } else if (in.peek() == '<') {
            if (!aux_skip(in)) {
                node.children.push_back(aux_element(in, depth + 1));
            }
        } else {
            node.text.text += aux_character(in);
        }
    }
    // the end tag has the name of the start tag
    const Place end = in.place();
    in.take();
    in.take();
    const std::string name = in.take_name();
    in.skip_space();
    if (name != node.name || in.peek() != '>') {
        priv_fail(Error::converter_issue, end,
                  "</" + name + "> does not close <" + node.name + "> of line " +
                      std::to_string(node.place.line));
    }
    in.take();
    return node;
}

/// Takes the byte order mark, the declaration and the comments in front of the root element.
void aux_prolog(Reader &in) {
    if (in.ahead("\xEF\xBB\xBF")) {
        in.take_until("\xBF", "the byte order mark");
    }
    for (in.skip_space(); aux_skip(in); in.skip_space()) {
    }
    if (in.peek() != '<') {
        priv_fail(Error::converter_issue, in.place(), "the file holds no XML element");
    }
}

/// Takes the comments behind the root element, after which the file ends.
void aux_epilog(Reader &in, const std::string &root) {
    for (in.skip_space(); aux_skip(in); in.skip_space()) {
    }
    if (!in.done()) {
        priv_fail(Error::converter_issue, in.place(),
                  "the file goes on after the end of <" + root + ">");
    }
}


// Files -------------------------------------------------------------------------------------------

/// The path of the file, or with the ending .xml if only that file exists.
std::string aux_path(const std::string &file) {
    const bool bare = !std::ifstream(file).good() && std::ifstream(file + ".xml").good();
    return bare ? file + ".xml" : file;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_fail(Error::Id id, const Place &place, const std::string &message) {
    // 1. the place in front of the message
    CORA_FAIL(id, place.file + ":" + std::to_string(place.line) + ": " + message);
}

void priv_warn(Warning::Id id, const Place &place, const std::string &message) {
    // 1. the place in front of the message
    warn(id, place.file + ":" + std::to_string(place.line) + ": " + message);
}

std::string priv_read_file(const std::string &file) {
    // 1. the bytes of the file
    std::ifstream in(file, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    // 2. refused if there is none
    if (!in.is_open() || in.bad()) {
        CORA_FAIL(Error::file_not_found, "cannot read the file '" + file + "'");
    }
    // 3. its text
    return text;
}

const std::string *XmlNode::find(const std::string &attribute) const {
    // 1. the first attribute of the name
    for (const auto &[key, value] : attributes) {
        if (key == attribute) {
            return &value;
        }
    }
    // 2. none
    return nullptr;
}

const std::string &XmlNode::at(const std::string &attribute) const {
    // 1. the attribute
    const std::string *value = find(attribute);
    // 2. a missing one is refused
    if (value == nullptr) {
        priv_fail(Error::converter_issue, place,
                  "<" + name + "> has no attribute '" + attribute + "'");
    }
    // 3. its value
    return *value;
}

Text XmlNode::text_of(const std::string &child) const {
    // 1. the first element of the name
    for (const XmlNode &c : children) {
        if (c.name == child) {
            return c.text;
        }
    }
    // 2. an empty text at this element
    return {"", place};
}

XmlNode priv_read_xml(const std::string &file) {
    // 1. the text of the file
    const std::string path = aux_path(file);
    Reader in(path, priv_read_file(path));
    // 2. the root with all it holds, behind comments
    aux_prolog(in);
    XmlNode root = aux_element(in, 1);
    // 3. nothing but comments follows
    aux_epilog(in, root.name);
    return root;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
