// record_testing - the texts of an object read back against the data it was built from
//
// The data is handed to the helper by the test (the numbers it drew itself, or the accessors),
// never taken from the record: the JSON object holds it exactly, the C++ statement holds every
// field as one run of numbers, MATLAB's statement and the printed block hold every number.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace test::record {

/// One field of the data: its path in the JSON fields ("Z/center"), its numbers in row-major order,
/// and whether the order of the numbers is free.
struct Field {
    std::string path;
    std::vector<double> value;
    bool unordered = false;
    /// A tensor of three or more dimensions, of which a block shows the shape alone.
    bool shape_only = false;
};

/// A field of the numbers of a tensor.
inline Field field(const std::string &path, const cora::Tensor &t) {
    const bool cut = t.ndim() > 2 && t.numel() != t.size(-2) * t.size(-1);
    return {path, t.data(), false, cut};
}

/// A random tensor of the shape: full-precision numbers of magnitude in (1, 9), either sign.
inline cora::Tensor random(cora::Rng &rng, const std::vector<int64_t> &shape) {
    std::size_t n = 1;
    for (const int64_t s : shape) {
        n *= std::size_t(s);
    }
    std::vector<double> v = rng.uniform(n, 1.0, 9.0);
    for (double &x : v) {
        x = rng.uniform(0.0, 1.0) < 0.5 ? -x : x;
    }
    return cora::Tensor::from_data(v, shape);
}

/// The numbers of a text in their order; digits inside a name ("x1", "float64") are none.
inline std::vector<double> numbers(const std::string &text) {
    std::vector<double> out;
    const auto digit = [&](std::size_t k) {
        return k < text.size() && std::isdigit(static_cast<unsigned char>(text[k])) != 0;
    };
    for (std::size_t k = 0; k < text.size();) {
        const bool sign = text[k] == '-' && digit(k + 1);
        if (!sign && !digit(k)) {
            ++k;
            continue;
        }
        const char before = k > 0 ? text[k - 1] : ' ';
        const bool name = std::isalnum(static_cast<unsigned char>(before)) != 0 || before == '_';
        char *end = nullptr;
        const double x = std::strtod(text.c_str() + k, &end);
        if (!name) {
            out.push_back(x);
        }
        k = std::size_t(end - text.c_str());
    }
    return out;
}

/// Whether a printed number shows x: up to the 5 significant digits of a block.
inline bool shows(double printed, double x) {
    return printed == x || std::abs(printed - x) <= 1e-4 * std::abs(x);
}

/// Whether every value is one of the numbers, each number used once.
inline bool holds_all(std::vector<double> printed, const std::vector<double> &values) {
    for (const double x : values) {
        const auto at =
            std::find_if(printed.begin(), printed.end(), [x](double p) { return shows(p, x); });
        if (at == printed.end()) {
            return false;
        }
        printed.erase(at);
    }
    return true;
}

/// Whether the values stand in the numbers one after another, exactly.
inline bool holds_run(const std::vector<double> &printed, const std::vector<double> &values) {
    return values.empty() || std::search(printed.begin(), printed.end(), values.begin(),
                                         values.end()) != printed.end();
}

/// Whether the values stand in the numbers in their order, others between them.
inline bool holds_in_order(const std::vector<double> &printed, const std::vector<double> &values) {
    auto at = printed.begin();
    for (const double x : values) {
        at = std::find_if(at, printed.end(), [x](double p) { return shows(p, x); });
        if (at == printed.end()) {
            return false;
        }
        ++at;
    }
    return true;
}

/// The numbers of a JSON value, nested arrays in row-major order.
inline void flatten(const cora::Json &j, std::vector<double> &out) {
    if (j.kind == cora::Json::Kind::number) {
        out.push_back(j.number());
    } else if (j.kind == cora::Json::Kind::string) {
        out.push_back(std::strtod(j.text.c_str(), nullptr));
    } else {
        for (const cora::Json &item : j.items) {
            flatten(item, out);
        }
    }
}

/// The member at a path of fields, nullptr if there is none.
inline const cora::Json *member(const cora::Json &object, const std::string &path) {
    const cora::Json *at = &object;
    for (std::size_t from = 0; at != nullptr && from <= path.size();) {
        const std::size_t to = std::min(path.find('/', from), path.size());
        const cora::Json *fields = at->find("fields");
        at = (fields != nullptr ? fields : at)->find(path.substr(from, to - from));
        from = to + 1;
    }
    return at;
}

/// The JSON object holds every field exactly.
inline void check_json(const cora::Record &record, const std::vector<Field> &data,
                       const std::string &what) {
    const cora::Json json = cora::Json::parse(cora::to_json(record));
    check(json.at("type").text == record.type, what + ": the JSON names the class");
    for (const Field &f : data) {
        const cora::Json *value = member(json, f.path);
        if (value == nullptr) {
            check(false, what + ": the JSON has no field " + f.path);
            continue;
        }
        std::vector<double> got, want = f.value;
        flatten(*value, got);
        if (f.unordered) {
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
        }
        check(got == want, what + ": the JSON field " + f.path + " is the data: " + value->dump());
    }
}

/// The block shows every number of the data.
inline void check_block(const cora::Record &record, const std::vector<Field> &data,
                        const std::string &what) {
    const std::string block = cora::display(record, cora::terminal::Style{0, true, false});
    std::vector<double> all;
    for (const Field &f : data) {
        if (!f.shape_only) {
            all.insert(all.end(), f.value.begin(), f.value.end());
        }
    }
    check(block.rfind(record.type, 0) == 0, what + ": the block names the class: " + block);
    check(holds_all(numbers(block), all), what + ": the block shows the data: " + block);
}

/// JSON, block and, for a printable object, the C++ statement and MATLAB's statement, which calls
/// `abbreviation` ("" if MATLAB has no constructor of the object).
inline void check_texts(const cora::Record &record, const std::vector<Field> &data,
                        const std::string &abbreviation, const std::string &what) {
    check_json(record, data, what);
    check_block(record, data, what);
    if (!record.printable) {
        return;
    }
    const std::string cpp = cora::print(record, cora::Format::cpp);
    check(cpp.rfind(record.type + " ", 0) == 0, what + ": a statement of the class: " + cpp);
    for (const Field &f : data) {
        check(f.unordered ? holds_all(numbers(cpp), f.value) : holds_run(numbers(cpp), f.value),
              what + ": the C++ statement holds " + f.path + ": " + cpp);
    }
    if (abbreviation.empty()) {
        return;
    }
    const std::string matlab = cora::print(record, cora::Format::matlab);
    check(matlab.find(" = " + abbreviation + "(") != std::string::npos,
          what + ": MATLAB's constructor " + abbreviation + ": " + matlab);
    std::vector<double> all;
    for (const Field &f : data) {
        all.insert(all.end(), f.value.begin(), f.value.end());
    }
    check(holds_all(numbers(matlab), all), what + ": MATLAB holds the data: " + matlab);
}

} // namespace test::record

// ---------------------------------------  END OF CODE  ---------------------------------------- //
