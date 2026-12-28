// test_lean_specification_lists - the operations on lists of specifications against CORALean
//
// add, isempty and splitLogic of random lists of set and logic specifications against
// specification.lists: the specifications that CORA.cpp returns are the oracle's, in its order
// (Specification.lists_spec: the joined list holds if and only if both do, and the two parts
// together if and only if the list does).

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/@specification/add.m
// ORACLE: specification/@specification/isempty.m
// ORACLE: specification/@specification/splitLogic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/specification.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The k-th specification: a safe set, an unsafe set or a logic formula with the bound k, and its
/// label.
Specification aux_specification(int kind, int k, std::string &label) {
    const Polytope P(Tensor({{1.0}}), Tensor({double(k)}));
    if (kind == 2) {
        const Stl phi = Stl::in(StlExpr::variables("x", 1), P);
        label = "logic:" + phi.to_string();
        return Specification::logic(phi);
    }
    label = (kind == 0 ? "safeSet:" : "unsafeSet:") + std::to_string(k);
    return kind == 0 ? Specification::safe_set(P) : Specification::unsafe_set(P);
}

/// The label of a specification that CORA.cpp returns.
std::string aux_label(const Specification &spec) {
    if (spec.type() == SpecType::logic) {
        return "logic:" + spec.formula().to_string();
    }
    const double b = spec.set().as<Polytope>().constraints().b.data()[0];
    return (spec.type() == SpecType::safe_set ? "safeSet:" : "unsafeSet:") +
           std::to_string(static_cast<int>(b));
}

std::vector<std::string> aux_labels(const std::vector<Specification> &specs) {
    std::vector<std::string> out;
    out.reserve(specs.size());
    for (const Specification &spec : specs) {
        out.push_back(aux_label(spec));
    }
    return out;
}

/// A list of size specifications of random kinds, numbered from `from`.
std::vector<Specification> aux_list(oracle::Random &rnd, int size, int from,
                                    std::vector<std::string> &labels) {
    std::vector<Specification> out;
    for (int k = 0; k < size; ++k) {
        std::string label;
        const int kind = static_cast<int>(rnd.uniform(0.0, 3.0));
        out.push_back(aux_specification(kind, from + k, label));
        labels.push_back(label);
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("specification.lists")) {
        return test::finish("lean specification lists");
    }
    oracle::run("specification.lists", [](oracle::Random &rnd) {
        for (int size = 0; size < 8; ++size) {
            std::vector<std::string> first, second;
            const std::vector<Specification> a = aux_list(rnd, size, 0, first);
            const std::vector<Specification> b = aux_list(rnd, (size * 3) % 5, 10, second);
            const lean::SpecificationLists theirs = lean::specification_lists(first, second);
            test::check(aux_labels(add(a, b)) == theirs.added, "add");
            test::check(is_empty(a) == theirs.isempty, "isempty");
            const auto [non_logic, logic] = split_logic(a);
            test::check(aux_labels(non_logic) == theirs.non_logic, "splitLogic: the sets");
            test::check(aux_labels(logic) == theirs.logic, "splitLogic: the formulas");
        }
    });
    return test::finish("lean specification lists");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
