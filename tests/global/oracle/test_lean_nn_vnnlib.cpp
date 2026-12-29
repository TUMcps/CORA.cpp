// test_lean_nn_vnnlib - parse_vnnlib against the CORALean oracle
//
// Bit for bit at nearest: random properties of both versions, with sums, products and negations of
// terms, repeated variables, decimal numbers of up to 20 digits, comments, nested and/or, relations
// of inputs and several networks. Sizes, cases (bounds, relations, polytopes, their order) and
// networks are compared, and a text is refused by one side exactly if it is by the other.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/neuralnetwork2cora/vnnlib2cora.m [reals]
// ORACLE: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v1.m [reals]
// ORACLE: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v2.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/vnnlib/vnnlib.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Texts ---------------------------------------------------------------------------------------

/// Random texts of one version, over n inputs and m outputs.
class Texts {
  public:
    Texts(oracle::Random &rnd, int version, int n, int m)
        : rnd_(rnd), version_(version), n_(n), m_(m) {}

    /// A whole number in [0, k).
    int pick(int k) { return std::min(k - 1, int(rnd_.uniform(0.0, double(k)))); }

    /// A whole property: the declarations, a box of the inputs and assertions of the outputs.
    std::string property() {
        std::string out = "; random (text\n" + declarations();
        for (int i = 0; i < n_; ++i) {
            const int low = pick(9) - 8;
            out += "(assert (>= " + name(false, i) + " " + std::to_string(low) + "." +
                   std::to_string(pick(1000)) + "))\n(assert (<= (* 3 " + name(false, i) + ") " +
                   std::to_string(5 + pick(9)) + "." + std::to_string(pick(100000)) + "e0)) ; up\n";
        }
        if (version_ == 2 && pick(3) == 0) {
            out += "(assert " + comparison(false) + ")";
        }
        for (int k = 1 + pick(2); k > 0; --k) {
            out += "(assert " + formula(2) + ")\n";
        }
        return out;
    }

  private:
    std::string declarations() {
        if (version_ == 2) {
            // the outputs in two networks, the inputs in one of two dimensions
            return "(vnnlib-version <2.0>)\n(declare-network f (declare-input X float32 [1, " +
                   std::to_string(n_) + "]) (declare-output Y float32 [1]))" +
                   "(declare-network g (isomorphic-to f) (declare-output V float32 [" +
                   std::to_string(m_ - 1) + "]))\n";
        }
        std::string out;
        for (int i = 0; i < n_ + m_; ++i) {
            out += "(declare-const " + name(i >= n_, i < n_ ? i : i - n_) + " Real)\n";
        }
        return out;
    }

    std::string name(bool output, int i) const {
        if (version_ == 1) {
            return (output ? "Y_" : "X_") + std::to_string(i);
        }
        if (!output) {
            return "X[0, " + std::to_string(i) + "]";
        }
        return i == 0 ? "Y[0]" : "V[" + std::to_string(i - 1) + "]";
    }

    /// A decimal number, some with an exponent or many digits.
    std::string number() {
        std::string out = pick(3) == 0 ? "-" : pick(9) == 0 ? "+" : "";
        out += std::to_string(pick(12));
        if (pick(4) > 0) {
            out += ".";
            for (int k = pick(3) == 0 ? 20 : pick(6); k > 0; --k) {
                out += std::to_string(pick(10));
            }
        }
        if (pick(6) == 0) {
            out += (pick(2) == 0 ? "e" : "E-") + std::to_string(pick(30));
        }
        return out;
    }

    /// A linear term over the outputs or the inputs.
    std::string term(bool output, int depth) {
        const int kind = depth == 0 ? pick(2) : pick(6);
        const auto part = [&] { return term(output, depth - 1); };
        switch (kind) {
        case 0:
            return name(output, pick(output ? m_ : n_));
        case 1:
            return number();
        case 2:
            return "(* " + number() + " " + part() + (pick(3) == 0 ? " " + number() : "") + ")";
        case 3:
            return "(+ " + part() + " " + part() + (pick(2) == 0 ? " " + part() : "") + ")";
        case 4:
            return "(- " + part() + ")";
        default:
            return "(- " + part() + "  " + part() + " " + part() + ")";
        }
    }

    std::string comparison(bool output) {
        const char *ops[] = {"<=", ">=", "<", ">", "=="};
        return "(" + std::string(ops[pick(5)]) + " " + term(output, 2) + "\n " + term(output, 1) +
               ")";
    }

    std::string formula(int depth) {
        if (depth == 0 || pick(4) == 0) {
            // a relation of the inputs, which only 2.0 allows
            if (version_ == 2 && pick(5) == 0) {
                return comparison(false);
            }
            // a bound of the inputs here and there, so that the cases differ in their inputs
            return pick(5) == 0 ? "(<= " + name(false, pick(n_)) + " " + number() + ")"
                                : comparison(true);
        }
        std::string out = pick(2) == 0 ? "(and" : "(or";
        for (int k = 1 + pick(3); k > 0; --k) {
            out += " " + formula(depth - 1);
        }
        return out + ")";
    }

    oracle::Random &rnd_;
    int version_, n_, m_;
};


// The Comparison ----------------------------------------------------------------------------------

/// Whether the bounds of the reply, null for none, are those of the tensor.
bool aux_same_bounds(const Json &theirs, const Tensor &bounds) {
    const std::vector<double> mine = bounds.data();
    bool same = theirs.items.size() == mine.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        const Json &v = theirs.items[i];
        const double x = mine[i];
        same = v.kind == Json::Kind::null ? std::isinf(x) : lean::Tensor::decode(v.text) == x;
    }
    return same;
}

/// The row of the reply as the numbers of its n variables.
std::vector<double> aux_dense(const Json &row, int64_t n) {
    std::vector<double> out(std::size_t(n), 0.0);
    for (const Json &entry : row.items) {
        out.at(std::size_t(std::stoll(entry.items.at(0).text))) =
            lean::Tensor::decode(entry.items.at(1).text);
    }
    return out;
}

/// Whether the rows of a polytope are those of A y <= b.
bool aux_same_polytope(const Json &theirs, const VnnLibPolytope &mine, int64_t m) {
    const std::vector<double> A = mine.A.data(), b = mine.b.data();
    bool same = theirs.items.size() == b.size() && A.size() == b.size() * std::size_t(m);
    for (std::size_t r = 0; same && r < b.size(); ++r) {
        const Json &row = theirs.items[r];
        const std::vector<double> a = aux_dense(row.at("row"), m);
        same = lean::Tensor::decode(row.at("constant").text) == b[r] &&
               std::equal(a.begin(), a.end(), A.begin() + std::ptrdiff_t(r) * m);
    }
    return same;
}

/// Whether the relations are the same, entry by entry.
bool aux_same_relations(const Json &theirs, const std::vector<VnnLibRelation> &mine) {
    bool same = theirs.items.size() == mine.size();
    for (std::size_t r = 0; same && r < mine.size(); ++r) {
        const Json &row = theirs.items[r].at("row");
        same = lean::Tensor::decode(theirs.items[r].at("constant").text) == mine[r].c &&
               row.items.size() == mine[r].a.size();
        for (std::size_t k = 0; same && k < mine[r].a.size(); ++k) {
            same = std::stoll(row.items[k].items.at(0).text) == mine[r].a[k].first &&
                   lean::Tensor::decode(row.items[k].items.at(1).text) == mine[r].a[k].second;
        }
    }
    return same;
}

/// Whether the variables of a network are the same: names, shapes and offsets.
bool aux_same_variables(const Json &theirs, const std::vector<VnnLibVariable> &mine) {
    bool same = theirs.items.size() == mine.size();
    for (std::size_t k = 0; same && k < mine.size(); ++k) {
        const Json &v = theirs.items[k];
        const std::vector<Json> &shape = v.at("shape").items;
        same = v.at("name").text == mine[k].name &&
               std::stoll(v.at("offset").text) == mine[k].offset &&
               shape.size() == mine[k].shape.size();
        for (std::size_t i = 0; same && i < shape.size(); ++i) {
            same = std::stoll(shape[i].text) == mine[k].shape[i];
        }
    }
    return same;
}

/// The property against the reply.
void aux_check(const lean::Reply &reply, const VnnLibProperty &P) {
    test::check(reply.get<int64_t>("version") == P.version, "the version");
    test::check(reply.get<int64_t>("inputs") == P.num_inputs, "the number of inputs");
    test::check(reply.get<int64_t>("outputs") == P.num_outputs, "the number of outputs");
    // the cases
    const std::vector<Json> cases = reply.get<Json>("cases").items;
    test::check(cases.size() == P.cases.size(), "the number of cases");
    for (std::size_t k = 0; k < std::min(cases.size(), P.cases.size()); ++k) {
        const VnnLibCase &c = P.cases[k];
        test::check(aux_same_bounds(cases[k].at("lo"), c.lo), "the lower bounds");
        test::check(aux_same_bounds(cases[k].at("hi"), c.hi), "the upper bounds");
        test::check(aux_same_relations(cases[k].at("relations"), c.relations), "the relations");
        const std::vector<Json> &polytopes = cases[k].at("polytopes").items;
        test::check(polytopes.size() == c.polytopes.size(), "the number of polytopes");
        for (std::size_t j = 0; j < std::min(polytopes.size(), c.polytopes.size()); ++j) {
            test::check(aux_same_polytope(polytopes[j], c.polytopes[j], P.num_outputs),
                        "a polytope");
        }
    }
    // the networks
    const std::vector<Json> networks = reply.get<Json>("networks").items;
    test::check(networks.size() == P.networks.size(), "the number of networks");
    for (std::size_t k = 0; k < std::min(networks.size(), P.networks.size()); ++k) {
        const VnnLibNetwork &N = P.networks[k];
        test::check(networks[k].at("name").text == N.name &&
                        networks[k].at("equalTo").text == N.equal_to &&
                        networks[k].at("isomorphicTo").text == N.isomorphic_to,
                    "the names of a network");
        test::check(aux_same_variables(networks[k].at("inputs"), N.inputs), "the inputs");
        test::check(aux_same_variables(networks[k].at("outputs"), N.outputs), "the outputs");
    }
}

/// The text on both sides, with the sizes if they are given; whether it was read.
bool aux_compare(const std::string &text, std::optional<int64_t> n = std::nullopt,
                 std::optional<int64_t> m = std::nullopt) {
    std::vector<lean::Operand> operands{{"text", text}};
    if (n) {
        operands.push_back({"n", *n});
    }
    if (m) {
        operands.push_back({"m", *m});
    }
    std::optional<VnnLibProperty> mine;
    try {
        mine = parse_vnnlib(text, n, m);
    } catch (const std::exception &) {
        mine.reset();
    }
    // the oracle's answer, or its refusal
    try {
        const lean::Reply reply = lean::ask("vnnlib.parse", operands);
        test::check(mine.has_value(), "only we refuse: " + text);
        if (mine) {
            aux_check(reply, *mine);
        }
    } catch (const std::exception &) {
        test::check(!mine, "only the oracle refuses: " + text);
    }
    return mine.has_value();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // 1. random properties of both versions
    for (const int version : {1, 2}) {
        oracle::run("vnnlib.parse", [&](oracle::Random &rnd) {
            int read = 0;
            for (int trial = 0; trial < 150; ++trial) {
                const int n = 1 + trial % 4, m = 2 + trial % 3;
                Texts texts(rnd, version, n, m);
                const bool sized = trial % 5 == 0;
                read +=
                    aux_compare(texts.property(), sized ? std::optional<int64_t>(n) : std::nullopt,
                                sized ? std::optional<int64_t>(m) : std::nullopt);
            }
            test::check(read > 50, "too few texts are read: " + std::to_string(read));
        });
    }
    // 2. what is read or refused by the letter
    oracle::run("vnnlib.parse", [&](oracle::Random &) {
        const std::string box = "(assert (<= X_0 1)) (assert (>= X_0 0)) ";
        for (const char *more : {"",
                                 "(assert (<= Y_0 1)",
                                 "(assert (<= Y_0 1)))",
                                 "(assert (<= X_0 Y_0))",
                                 "(assert (<= (* Y_0 Y_0) 1))",
                                 "(assert (<= (* 2 (+ Y_0 1) 3) 1))",
                                 "(assert (<= Y_0 inf))",
                                 "(assert (<= Y_0 0x10))",
                                 "(assert (<= Y_0 1e999))",
                                 "(assert (<= Y_0 1e-320))",
                                 "(assert (<= Y_0 .5))",
                                 "(assert (<= Y_0 5.))",
                                 "(assert (<= Y_0 .))",
                                 "(assert (<= Y_0 1.5.2))",
                                 "(assert (<= Y_0 1e))",
                                 "(assert (<= X_0 X_0))",
                                 "(assert (>= X_0 2))",
                                 "(assert (<= X_1 2))",
                                 "(assert (and (<= Y_0 1) (or)))",
                                 "(assert (or (and) (<= Y_0 1)))",
                                 "(assert (<= Y_3 1))",
                                 "(assert (<= Y_0 1 2))",
                                 "(assert (= Y_0 1))",
                                 "(assert ())",
                                 "(assert Y_0)",
                                 "(assert (<= (/ Y_0 2) 1))",
                                 "(assert (<= (- ) 1))",
                                 "(assert (<= (*) Y_0))",
                                 "(check-sat)",
                                 "(declare-const Z_0 Real)",
                                 "(declare-const X_ Real)",
                                 "(vnnlib-version <1.0>) (assert (<= Y_0 1))",
                                 "(vnnlib-version <2.0>)"}) {
            aux_compare(box + more, 1, 1);
        }
        // the sizes from the declarations, the largest index first
        test::check(aux_compare("(declare-const X_0 Real) (declare-const Y_1 Real)" + box +
                                "(declare-const Y_0 Real) (assert (<= Y_0 1))"),
                    "the sizes declared");
        const std::string head = "(vnnlib-version <2.0>)(declare-network f ";
        for (const char *more :
             {"(declare-hidden H float32 [2]))", "(declare-input X float32))",
              "(declare-input X float32 []) (declare-output Y float32 [2])) (assert (== X 1.5))",
              "(equal-to g) (declare-input X float32 [2])) (assert (<= X[2] 1))",
              "(declare-input X float32 [2])) (assert (<= X[0, 0] 1))", "(declare-input X))",
              ")"}) {
            aux_compare(head + more);
        }
        // an index beyond the shape, though not beyond the outputs
        const std::string two = head +
                                "(declare-input X float32 [1]) (declare-output Y float32 [2]))" +
                                "(declare-network g (declare-output V float32 [2, 2]))" +
                                "(assert (<= X[0] 1)) (assert (>= X[0] 0)) ";
        test::check(aux_compare(two + "(assert (<= V[1, 0] Y[1]))"), "indices inside");
        test::check(!aux_compare(two + "(assert (<= Y[2] 1))"), "an index beyond the shape");
        test::check(!aux_compare(two + "(assert (<= V[0, 2] 1))"), "a column beyond the shape");
        test::check(!aux_compare(head + "(declare-input X float32 [2]))", 3), "another size");
    });
    return test::finish("lean nn vnnlib");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
