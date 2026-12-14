// graph - the graph of a record drawn in the terminal, and its Mermaid and DOT sources
//
// A record with a graph (a network) has the fields inputs, layers and outputs, lists of nodes
// (name, class, shape; a layer inside a composite names it as parent and its path, 1, 2, ...; the
// merge of a composite names it with path 0; a composite has its number of paths and its
// aggregation), and edges, a list of (from, to, label). The terminal drawing puts one node per line
// under the one before, the line "│" between them. A composite splits the line into one column per
// path ("├──┬──┐", then its name and aggregation, muted); a path without layers is the line
// labelled "identity"; every column ends in "▼" on the merge node, a box over all columns, and the
// line goes on from its first column. Paths nest. The drawing is made only if the edges are
// exactly those of such a chain of paths from one input to one output and it fits options.width;
// else one line says why and names the Mermaid and DOT forms. Mermaid puts a composite in a
// subgraph and DOT in a cluster, the merge as a node of its own after it, the shapes in the
// labels. All three come from the same nodes and edges.
//
// Syntax:
//           std::string drawing = graph(record, style);
//           std::string drawing = graph(record, style, options);
//           std::string source = graph_source(record, format);
//
// See also: cora/global/display.h, src/global/display.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA displays a network as a list of its layers.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/terminal.h"
#include "global/help_text.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The nodes and edges -----------------------------------------------------------------------------

/// A node of the graph as the record lists it, with its place in the list.
struct Node {
    std::string name, shape, parent, aggregation;
    int64_t path = 0, paths = 0;
    std::size_t order = 0;
};

/// An edge of the graph: its ends and its label ("identity" or "").
struct Edge {
    std::string from, to, label;
};

/// The graph of a record: its nodes in order (inputs, layers, outputs) and its edges.
struct Graph {
    std::string type;
    std::vector<Node> nodes;
    std::size_t inputs = 0, outputs = 0;
    std::vector<Edge> edges;
    std::map<std::string, std::size_t> index;
};

/// The text of a field of a record by name, "" if it has none.
std::string aux_text(const Record &record, const std::string &name) {
    for (const RecordField &f : record.fields) {
        if (const auto *s = std::get_if<std::string>(&f.value); s != nullptr && f.name == name) {
            return *s;
        }
    }
    return "";
}

/// The integer of a field of a record by name, 0 if it has none.
int64_t aux_integer(const Record &record, const std::string &name) {
    for (const RecordField &f : record.fields) {
        if (const auto *i = std::get_if<std::int64_t>(&f.value); i != nullptr && f.name == name) {
            return *i;
        }
    }
    return 0;
}

/// The list of records of a field by name; none if the record has no such field.
const std::vector<Record> *aux_list(const Record &record, const std::string &name) {
    for (const RecordField &f : record.fields) {
        if (const auto *list = std::get_if<std::vector<Record>>(&f.value); f.name == name) {
            return list;
        }
    }
    return nullptr;
}

/// The graph of a record; Error::not_supported if it has none.
Graph aux_graph(const Record &record) {
    const std::array<const std::vector<Record> *, 3> lists = {
        aux_list(record, "inputs"), aux_list(record, "layers"), aux_list(record, "outputs")};
    const std::vector<Record> *edges = aux_list(record, "edges");
    if (std::count(lists.begin(), lists.end(), nullptr) > 0 || edges == nullptr) {
        CORA_FAIL(Error::not_supported,
                  record.type + " has no graph (the fields inputs, layers, outputs and edges)");
    }
    Graph g;
    g.type = record.type;
    for (const std::vector<Record> *list : lists) {
        for (const Record &r : *list) {
            g.index[aux_text(r, "name")] = g.nodes.size();
            g.nodes.push_back({aux_text(r, "name"), aux_text(r, "shape"), aux_text(r, "parent"),
                               aux_text(r, "aggregation"), aux_integer(r, "path"),
                               aux_integer(r, "paths"), g.nodes.size()});
        }
    }
    g.inputs = lists[0]->size();
    g.outputs = lists[2]->size();
    for (const Record &e : *edges) {
        g.edges.push_back({aux_text(e, "from"), aux_text(e, "to"), aux_text(e, "label")});
    }
    return g;
}

/// The node of a name; none if the graph has no such node.
const Node *aux_node(const Graph &g, const std::string &name) {
    const auto at = g.index.find(name);
    return at == g.index.end() ? nullptr : &g.nodes[at->second];
}

/// The composite whose subgraph holds a node: its parent, or for a merge (path 0) the parent of
/// its composite; "" at the top.
std::string aux_scope(const Graph &g, const Node &n) {
    if (n.path != 0 || n.parent.empty()) {
        return n.parent;
    }
    const Node *composite = aux_node(g, n.parent);
    return composite == nullptr ? "" : composite->parent;
}

/// Whether a node lies inside the subgraph of composite `scope` ("": the whole graph).
bool aux_inside(const Graph &g, const std::string &name, const std::string &scope) {
    for (const Node *n = aux_node(g, name); n != nullptr && !scope.empty();) {
        const std::string up = aux_scope(g, *n);
        if (up == scope) {
            return true;
        }
        n = up.empty() ? nullptr : aux_node(g, up);
    }
    return scope.empty();
}


// The chain of paths ------------------------------------------------------------------------------

/// A node of the chain, or a composite with its paths (each a chain) and its merge node.
struct Item {
    const Node *node = nullptr;
    std::vector<std::vector<Item>> paths = {};
    const Node *merge = nullptr;
};

/// The chain of the layers of path `path` of `parent` ("" and 0: the top), in order; `ok` false
/// if a composite has no merge node.
std::vector<Item> aux_chain(const Graph &g, const std::string &parent, int64_t path, bool &ok) {
    std::vector<Item> chain;
    for (std::size_t k = g.inputs; k + g.outputs < g.nodes.size(); ++k) {
        const Node &n = g.nodes[k];
        if (n.parent != parent || n.path != path || (path == 0 && !parent.empty())) {
            continue;
        }
        Item item{&n};
        for (int64_t p = 1; p <= n.paths; ++p) {
            item.paths.push_back(aux_chain(g, n.name, p, ok));
        }
        for (const Node &m : g.nodes) {
            item.merge = n.paths > 0 && m.parent == n.name && m.path == 0 ? &m : item.merge;
        }
        ok = ok && (n.paths == 0 || item.merge != nullptr);
        chain.push_back(std::move(item));
    }
    return chain;
}

/// The edges a chain implies after the node `before`; returns its last node.
std::string aux_chain_edges(const std::vector<Item> &chain, std::string before,
                            std::multiset<std::pair<std::string, std::string>> &edges) {
    for (const Item &item : chain) {
        if (item.paths.empty()) {
            edges.insert({before, item.node->name});
            before = item.node->name;
            continue;
        }
        for (const std::vector<Item> &path : item.paths) {
            edges.insert({aux_chain_edges(path, before, edges), item.merge->name});
        }
        before = item.merge->name;
    }
    return before;
}

/// Whether the edges of the graph are exactly those of its chain from its one input to its one
/// output.
bool aux_is_chain(const Graph &g, const std::vector<Item> &chain) {
    if (g.inputs != 1 || g.outputs != 1) {
        return false;
    }
    std::multiset<std::pair<std::string, std::string>> implied, given;
    implied.insert({aux_chain_edges(chain, g.nodes.front().name, implied), g.nodes.back().name});
    for (const Edge &e : g.edges) {
        given.insert({e.from, e.to});
    }
    return implied == given;
}


// The drawing -------------------------------------------------------------------------------------

/// A line of the drawing: its text with escape sequences, and its width on the terminal.
struct Line {
    std::string text;
    std::size_t width = 0;
};

/// The lines of a part of the drawing.
using Block = std::vector<Line>;

/// The width of a text on the terminal: its code points.
std::size_t aux_points(const std::string &text) {
    return std::size_t(std::count_if(text.begin(), text.end(), [](char ch) {
        return (static_cast<unsigned char>(ch) & 0xC0U) != 0x80U;
    }));
}

/// Box characters in the grey of the borders; without Unicode their ASCII forms.
Line aux_art(const std::string &text, const terminal::Style &style) {
    static const std::vector<std::pair<std::string, std::string>> ascii = {
        {"│", "|"}, {"├", "+"}, {"┬", "+"}, {"┐", "+"}, {"┌", "+"},
        {"┘", "+"}, {"─", "-"}, {"▼", "v"}, {"·", "-"}};
    std::string out = text;
    for (const auto &[from, to] : ascii) {
        for (std::size_t at = out.find(from); !style.unicode && at != std::string::npos;
             at = out.find(from, at)) {
            out.replace(at, from.size(), to);
        }
    }
    return {terminal::paint(out, terminal::Role::muted, style), aux_points(out)};
}

/// The line `line` with `piece` after it, at column `at` (spaces between).
void aux_put(Line &line, const Line &piece, std::size_t at = 0) {
    if (at > line.width) {
        line.text += std::string(at - line.width, ' ');
        line.width = at;
    }
    line.text += piece.text;
    line.width += piece.width;
}

/// The line of a node: its name, then its shape in parentheses, muted.
Line aux_node_line(const Node &node, const terminal::Style &style) {
    if (node.shape.empty()) {
        return {node.name, aux_points(node.name)};
    }
    // the shape as the block shows it; its width without the escape sequences
    const std::string plain = shown_shape(node.shape, terminal::Style{0, style.unicode, false});
    return {node.name + " " + shown_shape(node.shape, style),
            aux_points(node.name) + 1 + aux_points(plain)};
}

/// A line of the box character `text` at the columns `at`.
Line aux_marks(const std::vector<std::size_t> &at, const std::string &text,
               const terminal::Style &style) {
    Line line;
    for (const std::size_t x : at) {
        aux_put(line, aux_art(text, style), x);
    }
    return line;
}

/// A rule from column 0 to `last`: `left` and `right` at its ends, `cross` at the columns `at`,
/// "─" between.
Line aux_rule(std::size_t last, const std::vector<std::size_t> &at, const std::string &left,
              const std::string &cross, const std::string &right, const terminal::Style &style) {
    std::string text;
    for (std::size_t x = 0; x <= last; ++x) {
        const bool inner = std::find(at.begin(), at.end(), x) != at.end();
        text += x == 0 ? left : x == last ? right : inner ? cross : "─";
    }
    return aux_art(text, style);
}

/// The widest line of a block.
std::size_t aux_block_width(const Block &block) {
    std::size_t width = 0;
    for (const Line &line : block) {
        width = std::max(width, line.width);
    }
    return width;
}

/// The columns of the paths side by side, each a chain or the line "identity", every column
/// continued by "│" below its end: their lines, between the split and the arrows.
Block aux_columns(const std::vector<Block> &columns, const std::vector<std::size_t> &at,
                  const terminal::Style &style) {
    std::size_t height = 0;
    for (const Block &c : columns) {
        height = std::max(height, c.size());
    }
    Block lines = {aux_marks(at, "│", style)};
    for (std::size_t r = 0; r < height; ++r) {
        Line line;
        for (std::size_t i = 0; i < columns.size(); ++i) {
            aux_put(line, r < columns[i].size() ? columns[i][r] : aux_art("│", style), at[i]);
        }
        lines.push_back(line);
    }
    lines.push_back(aux_marks(at, "│", style));
    lines.push_back(aux_marks(at, "▼", style));
    return lines;
}

/// The lines of a composite whose paths are drawn as `columns`: the split with its name and
/// aggregation, the columns, the arrows, and the merge node in a box over all columns.
Block aux_composite(const Item &item, const std::vector<Block> &columns,
                    const terminal::Style &style) {
    // each column three columns after the widest line of the one before
    std::vector<std::size_t> at = {0};
    for (const Block &column : columns) {
        at.push_back(at.back() + aux_block_width(column) + 3);
    }
    at.pop_back();
    // the split, the label after it
    const std::size_t last = at.back();
    Line split = at.size() == 1 ? aux_art("│", style) : aux_rule(last, at, "├", "┬", "┐", style);
    const std::string label = item.node->name + " · " + item.node->aggregation;
    aux_put(split, aux_art(label, style), split.width + 2);
    Block lines = {split};
    for (const Line &line : aux_columns(columns, at, style)) {
        lines.push_back(line);
    }
    // the merge node in its box
    const Line merge = aux_node_line(*item.merge, style);
    const std::size_t right = std::max(last, merge.width + 3);
    Line middle = aux_art("│", style);
    aux_put(middle, merge, 2);
    aux_put(middle, aux_art("│", style), right);
    lines.push_back(aux_rule(right, {}, "┌", "─", "┐", style));
    lines.push_back(middle);
    lines.push_back(aux_rule(right, {}, "├", "─", "┘", style));
    return lines;
}

/// The lines of a chain: each node under the one before with "│" between, each composite as its
/// columns and its merge box.
Block aux_draw(const std::vector<Item> &chain, const terminal::Style &style) {
    Block lines;
    for (std::size_t k = 0; k < chain.size(); ++k) {
        if (!chain[k].paths.empty()) {
            // a composite: its paths drawn as columns ("identity" for an empty one), then joined
            std::vector<Block> columns;
            for (const std::vector<Item> &path : chain[k].paths) {
                columns.push_back(path.empty() ? Block{{"identity", 8}} : aux_draw(path, style));
            }
            for (const Line &line : aux_composite(chain[k], columns, style)) {
                lines.push_back(line);
            }
            continue;
        }
        if (k > 0) {
            lines.push_back(aux_art("│", style));
        }
        lines.push_back(aux_node_line(*chain[k].node, style));
    }
    return lines;
}

/// The whole drawing: the input, the chain, the output, "│" between them.
Block aux_drawing(const Graph &g, const std::vector<Item> &chain, const terminal::Style &style) {
    Block lines = {aux_node_line(g.nodes.front(), style)};
    const Block body = aux_draw(chain, style);
    if (!chain.empty() && chain.front().paths.empty()) {
        lines.push_back(aux_art("│", style));
    }
    for (const Line &line : body) {
        lines.push_back(line);
    }
    lines.push_back(aux_art("│", style));
    lines.push_back(aux_node_line(g.nodes.back(), style));
    return lines;
}


// The header and the shown drawing ---------------------------------------------------------------

/// The header of the drawing: the class bold in the blue of infos, " graph" bold, then `end`.
std::string aux_header(const std::string &type, const std::string &end,
                       const terminal::Style &style) {
    return terminal::paint(terminal::paint(type, terminal::Role::info, style), terminal::Role::bold,
                           style) +
           terminal::paint(" graph:", terminal::Role::bold, style) + end;
}

/// The line that says why the terminal does not draw the graph, and what does.
std::string aux_refusal(const Graph &g, const std::string &why, const terminal::Style &style) {
    return aux_header(g.type,
                      " " + why + "; its Mermaid or DOT form draws it (format \"mermaid\" " +
                          "or \"dot\")",
                      style);
}

/// The header and the drawing indented by two columns, or the line that says it is wider than
/// `width` columns.
std::string aux_shown(const Graph &g, const Block &lines, std::size_t width,
                      const terminal::Style &style) {
    const std::size_t needed = aux_block_width(lines) + 2;
    if (needed > width) {
        return aux_refusal(g,
                           "it is wider than the terminal (" + std::to_string(needed) + " > " +
                               std::to_string(width) + " columns)",
                           style);
    }
    std::string out = aux_header(g.type, "", style);
    for (const Line &line : lines) {
        out += "\n  " + line.text;
    }
    return out;
}


// Mermaid and DOT ---------------------------------------------------------------------------------

/// The identifier of a node in Mermaid and DOT: its name with "_" for every other character.
std::string aux_id(const std::string &name) {
    std::string id = name;
    std::replace_if(
        id.begin(), id.end(), [](char ch) { return !std::isalnum(static_cast<unsigned char>(ch)); },
        '_');
    return id;
}

/// The label of a node: its name and its shape, "linear_1 (4 → 16)"; quotes as apostrophes.
std::string aux_label(const Node &n) {
    std::string label = n.name + (n.shape.empty() ? "" : " (" + n.shape + ")");
    std::replace(label.begin(), label.end(), '"', '\'');
    return label;
}

/// The edges into the node `to` in Mermaid order: by the place of their source.
std::vector<const Edge *> aux_edges_into(const Graph &g, const std::string &to) {
    std::vector<const Edge *> edges;
    for (const Edge &e : g.edges) {
        if (e.to == to) {
            edges.push_back(&e);
        }
    }
    std::stable_sort(edges.begin(), edges.end(), [&g](const Edge *a, const Edge *b) {
        return g.index.at(a->from) < g.index.at(b->from);
    });
    return edges;
}

/// What Mermaid writes for a node: its id, with its label the first time.
std::string aux_mermaid_ref(const Node &n, std::set<std::string> &defined) {
    return defined.insert(n.name).second ? aux_id(n.name) + "[\"" + aux_label(n) + "\"]"
                                         : aux_id(n.name);
}

/// The Mermaid line of an edge.
std::string aux_mermaid_edge(const Graph &g, const Edge &e, const std::string &indent,
                             std::set<std::string> &defined) {
    const std::string from = aux_mermaid_ref(g.nodes[g.index.at(e.from)], defined);
    const std::string arrow = e.label.empty() ? " --> " : " -- " + e.label + " --> ";
    return indent + from + arrow + aux_mermaid_ref(g.nodes[g.index.at(e.to)], defined) + "\n";
}

/// Whether a node has an edge to a node of the same subgraph.
bool aux_feeds_scope(const Graph &g, const Node &n) {
    return std::any_of(g.edges.begin(), g.edges.end(), [&](const Edge &e) {
        return e.from == n.name && aux_scope(g, g.nodes[g.index.at(e.to)]) == aux_scope(g, n);
    });
}

/// The Mermaid lines of the subgraph of composite `scope` ("": the whole graph): per node the
/// edges into it from inside, a node with none and no edge on inside alone; per composite its
/// subgraph, then the edges into it from the rest of this one.
std::string aux_mermaid_scope(const Graph &g, const std::string &scope, const std::string &indent,
                              std::set<std::string> &defined) {
    std::string out;
    for (const Node &n : g.nodes) {
        if (aux_scope(g, n) != scope) {
            continue;
        }
        // a composite: its subgraph, then the edges into it from outside it but inside this scope
        if (n.paths > 0) {
            out += indent + "subgraph " + aux_id(n.name) + "[\"" + n.name + " · " + n.aggregation +
                   "\"]\n" + aux_mermaid_scope(g, n.name, indent + "  ", defined) + indent +
                   "end\n";
            for (const Node &m : g.nodes) {
                for (const Edge *e : aux_inside(g, m.name, n.name) ? aux_edges_into(g, m.name)
                                                                   : std::vector<const Edge *>{}) {
                    out += !aux_inside(g, e->from, n.name) && aux_inside(g, e->from, scope)
                               ? aux_mermaid_edge(g, *e, indent, defined)
                               : "";
                }
            }
            continue;
        }
        // a node: the edges into it from this scope, or the node alone if it has none
        const std::size_t before = out.size();
        for (const Edge *e : aux_edges_into(g, n.name)) {
            out += aux_inside(g, e->from, scope) ? aux_mermaid_edge(g, *e, indent, defined) : "";
        }
        if (out.size() == before && !defined.contains(n.name) && !aux_feeds_scope(g, n)) {
            out += indent + aux_mermaid_ref(n, defined) + "\n";
        }
    }
    return out;
}

/// The DOT lines of the nodes of composite `scope` ("": the whole graph), each composite a cluster.
std::string aux_dot_scope(const Graph &g, const std::string &scope, const std::string &indent) {
    std::string out;
    for (const Node &n : g.nodes) {
        if (aux_scope(g, n) != scope) {
            continue;
        }
        out += n.paths > 0 ? indent + "subgraph cluster_" + aux_id(n.name) + " { label=\"" +
                                 n.name + " · " + n.aggregation + "\";\n" +
                                 aux_dot_scope(g, n.name, indent + "  ") + indent + "}\n"
                           : indent + aux_id(n.name) + " [label=\"" + aux_label(n) + "\"];\n";
    }
    return out;
}

/// The DOT lines of the edges, in the order of their targets.
std::string aux_dot_edges(const Graph &g) {
    std::string out;
    for (const Node &n : g.nodes) {
        for (const Edge *e : aux_edges_into(g, n.name)) {
            out += "  " + aux_id(e->from) + " -> " + aux_id(e->to) +
                   (e->label.empty() ? "" : " [label=\"" + e->label + "\"]") + ";\n";
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string graph(const Record &record, const terminal::Style &style,
                  const DisplayOptions &options) {
    // 1. the nodes and edges, and the chain of paths they form from the input
    const Graph g = aux_graph(record);
    bool ok = true;
    const std::vector<Item> chain = aux_chain(g, "", 0, ok);
    // 2. a graph that is no such chain: the line that says so
    if (!ok || !aux_is_chain(g, chain)) {
        return aux_refusal(g, "its edges cross its paths, which the terminal does not draw", style);
    }
    // 3. the drawing, and the width it may take
    const Block lines = aux_drawing(g, chain, style);
    const std::size_t width = detail::text_width(std::size_t(std::max<int64_t>(options.width, 0)));
    // 4. result: the header and the drawing indented, or the line that says it is too wide
    return aux_shown(g, lines, width, style);
}

std::string graph_source(const Record &record, Format format) {
    // 1. the nodes and edges
    const Graph g = aux_graph(record);
    // 2. Mermaid: the flowchart top down, a subgraph per composite, the edges by their targets
    if (format == Format::mermaid) {
        std::set<std::string> defined;
        return "flowchart TD\n" + aux_mermaid_scope(g, "", "  ", defined);
    }
    // 3. another format: none of the graph's
    if (format != Format::dot) {
        CORA_FAIL(Error::wrong_value, "the source of a graph is Mermaid or DOT");
    }
    // 4. result: DOT's digraph, the nodes (a cluster per composite) and then the edges
    return "digraph " + aux_id(g.type) +
           " {\n  rankdir=TB; node [shape=box, fontname=\"Helvetica\"];\n" +
           aux_dot_scope(g, "", "  ") + aux_dot_edges(g) + "}\n";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
