// The parts of litenpu_bench that don't need a model: lists of values, statistics and output formats.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace litenpu::bench {

// Reads a number without a sign. False if it is anything else or does not fit.
inline bool ParseNumber(std::string_view text, uint32_t& out) {
  if (text.empty()) return false;
  uint64_t n = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    n = n * 10u + static_cast<uint64_t>(c - '0');
    if (n > std::numeric_limits<uint32_t>::max()) return false;
  }
  out = static_cast<uint32_t>(n);
  return true;
}

inline std::vector<std::string> SplitList(std::string_view text) {
  std::vector<std::string> out;
  for (size_t begin = 0; begin <= text.size();) {
    const size_t end = std::min(text.find(',', begin), text.size());
    out.emplace_back(text.substr(begin, end - begin));
    begin = end + 1u;
  }
  return out;
}

// Adds the values of a list such as "1,2,8-32*2": numbers, and ranges first-last, first-last+step or first-last*factor.
inline bool ParseNumbers(std::string_view text, std::vector<uint32_t>& out) {
  constexpr size_t kMost = 1000;  // a longer list is a mistake
  for (const std::string& part : SplitList(text)) {
    const std::string_view item = part;
    const size_t dash = item.find('-');
    uint32_t first = 0;
    if (!ParseNumber(item.substr(0, dash), first)) return false;
    uint32_t last = first;
    uint32_t step = 1;
    bool multiply = false;
    if (dash != std::string_view::npos) {
      const std::string_view rest = item.substr(dash + 1u);
      const size_t op = rest.find_first_of("+*");
      if (!ParseNumber(rest.substr(0, op), last) || last < first) return false;
      if (op != std::string_view::npos) {
        multiply = rest[op] == '*';
        if (!ParseNumber(rest.substr(op + 1u), step)) return false;
      }
      if (multiply ? step < 2u || first == 0u : step == 0u) return false;  // would never end
    }
    for (uint64_t v = first; v <= last; v = multiply ? v * step : v + step) {
      if (out.size() == kMost) return false;
      out.push_back(static_cast<uint32_t>(v));
    }
  }
  return true;
}

inline double Mean(const std::vector<double>& v) {
  double sum = 0.0;
  for (double x : v) sum += x;
  return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

// The deviation of a sample, with n - 1. 0 for fewer than two values.
inline double Deviation(const std::vector<double>& v) {
  if (v.size() < 2u) return 0.0;
  const double mean = Mean(v);
  double sum = 0.0;
  for (double x : v) sum += (x - mean) * (x - mean);
  return std::sqrt(sum / static_cast<double>(v.size() - 1u));
}

// One measurement: names and values in the order of the columns.
using Value = std::variant<std::string, uint64_t, double, bool, std::vector<double>>;
using Row = std::vector<std::pair<std::string, Value>>;

inline const Value* Find(const Row& row, std::string_view name) {
  for (const auto& [key, value] : row) {
    if (key == name) return &value;
  }
  return nullptr;
}

inline std::string Number(double v, const char* format = "%.6f") {
  if (!std::isfinite(v)) return "null";
  char text[400];
  std::snprintf(text, sizeof(text), format, v);
  for (char& c : text) c = c == ',' ? '.' : c;  // some locales
  return text;
}

inline std::string JsonText(std::string_view text) {
  std::string out = "\"";
  for (char c : text) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (byte < 0x20u) {
      char code[8];
      std::snprintf(code, sizeof(code), "\\u%04x", static_cast<unsigned>(byte));
      out += code;
    } else {
      out += c;
    }
  }
  return out + '"';
}

inline std::string ToJson(const Value& value) {
  if (const auto* s = std::get_if<std::string>(&value)) return JsonText(*s);
  if (const auto* n = std::get_if<uint64_t>(&value)) return std::to_string(*n);
  if (const auto* d = std::get_if<double>(&value)) return Number(*d);
  if (const auto* b = std::get_if<bool>(&value)) return *b ? "true" : "false";
  std::string out = "[";
  for (double d : std::get<std::vector<double>>(value)) out += (out.size() > 1u ? ", " : " ") + Number(d, "%.10g");
  return out + (out.size() > 1u ? " ]" : "]");
}

// An object on one line, or with a line for each field.
inline std::string RowToJson(const Row& row, bool one_line) {
  std::string out = one_line ? "{" : "  {\n";
  for (size_t i = 0; i < row.size(); ++i) {
    if (!one_line) out += "    ";
    out += JsonText(row[i].first) + ": " + ToJson(row[i].second);
    if (i + 1u < row.size()) out += one_line ? ", " : ",";
    if (!one_line) out += '\n';
  }
  return out + (one_line ? "}" : "  }");
}

// The lists of samples are only in the JSON formats, as in llama-bench.
inline std::string CsvHeader(const Row& row) {
  std::string out;
  for (const auto& [key, value] : row) {
    if (!std::holds_alternative<std::vector<double>>(value)) out += (out.empty() ? "" : ",") + key;
  }
  return out;
}

inline std::string RowToCsv(const Row& row) {
  std::string out;
  bool first = true;
  for (const auto& [key, value] : row) {
    if (std::holds_alternative<std::vector<double>>(value)) continue;
    std::string text = std::holds_alternative<std::string>(value) ? std::get<std::string>(value) : ToJson(value);
    std::string quoted = "\"";
    for (char c : text) quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
    out += (first ? "" : ",") + quoted + '"';
    first = false;
  }
  return out;
}

// Cells of a Markdown table. The first columns hold text and the last n_right numbers.
inline std::string MarkdownLine(const std::vector<std::string>& cells, const std::vector<size_t>& widths, size_t n_right) {
  std::string out = "|";
  for (size_t i = 0; i < cells.size(); ++i) {
    std::string cell;
    for (char c : cells[i]) cell += c == '|' ? std::string("\\|") : std::string(1, c);
    size_t shown = 0;  // characters, not bytes: the plus-minus sign has two
    for (char c : cell) shown += (static_cast<unsigned char>(c) & 0xC0u) != 0x80u ? 1u : 0u;
    const std::string space(widths[i] > shown ? widths[i] - shown : 0u, ' ');
    out += ' ' + (i + n_right >= cells.size() ? space + cell : cell + space) + " |";
  }
  return out;
}

inline std::string MarkdownRule(const std::vector<size_t>& widths, size_t n_right) {
  std::string out = "|";
  for (size_t i = 0; i < widths.size(); ++i) {
    const bool right = i + n_right >= widths.size();
    out += std::string(" ") + (right ? "" : ":") + std::string(widths[i] - 1u, '-') + (right ? ":" : "") + " |";
  }
  return out;
}

}  // namespace litenpu::bench
