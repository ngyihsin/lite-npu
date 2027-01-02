// Multiple-choice tests for litenpu_perplexity: the files and the rules of HellaSwag and Winogrande as in llama-perplexity.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace litenpu::choice {

struct Task {
  size_t number = 0;                  // its place in the file, from 0 on
  std::vector<std::string> texts;     // the whole text with each answer
  std::vector<std::string> openings;  // Winogrande: the text up to the end of the answer. Otherwise empty
  size_t right = 0;
};

inline std::vector<std::string> Lines(std::string_view text) {
  std::vector<std::string> lines;
  while (!text.empty()) {
    const size_t end = text.find('\n');
    std::string line(text.substr(0, end));
    if (!line.empty() && line.back() == '\r') line.pop_back();
    lines.push_back(std::move(line));
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1u);
  }
  return lines;
}

// Six lines for each task: the start of a text, the number of the right ending (0 to 3), and the 4 endings.
// Returns an error, or an empty text.
inline std::string ParseHellaSwag(std::string_view text, std::vector<Task>& out) {
  const std::vector<std::string> lines = Lines(text);
  out.clear();
  if (lines.empty() || lines.size() % 6u != 0u) return "the number of lines is not a multiple of 6";
  for (size_t i = 0; i < lines.size(); i += 6u) {
    const std::string& right = lines[i + 1u];
    if (right.size() != 1u || right[0] < '0' || right[0] > '3') {
      return "line " + std::to_string(i + 2u) + " is not a number from 0 to 3";
    }
    Task task;
    task.number = i / 6u;
    task.right = static_cast<size_t>(right[0] - '0');
    for (size_t k = 2; k < 6u; ++k) task.texts.push_back(lines[i] + " " + lines[i + k]);
    out.push_back(std::move(task));
  }
  return {};
}

// The fields of a line of a CSV file. False if a quote is not closed.
inline bool SplitCsv(const std::string& line, std::vector<std::string>& out) {
  out.assign(1, {});
  bool quoted = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (c == '"' && quoted && i + 1u < line.size() && line[i + 1u] == '"') {
      out.back() += c;
      ++i;
    } else if (c == '"') {
      quoted = !quoted;
    } else if (c == ',' && !quoted) {
      out.emplace_back();
    } else {
      out.back() += c;
    }
  }
  return !quoted;
}

// A CSV line for each task: a number, a sentence with _ for the missing word, two words, and which is right (1 or 2).
inline std::string ParseWinogrande(std::string_view text, std::vector<Task>& out) {
  const std::vector<std::string> lines = Lines(text);
  out.clear();
  std::vector<std::string> fields;
  for (size_t i = 0; i < lines.size(); ++i) {
    const std::string where = "line " + std::to_string(i + 1u);
    if (!SplitCsv(lines[i], fields) || fields.size() != 5u) return where + " does not have 5 fields";
    const size_t gap = fields[1].find('_');
    if (gap == std::string::npos) return where + " has no _ for the missing word";
    if (fields[4] != "1" && fields[4] != "2") return where + " does not end with 1 or 2";
    Task task;
    task.number = i;
    task.right = fields[4] == "1" ? 0u : 1u;
    for (size_t k = 2; k < 4u; ++k) {
      task.openings.push_back(fields[1].substr(0, gap) + fields[k]);
      task.texts.push_back(task.openings.back() + fields[1].substr(gap + 1u));
    }
    out.push_back(std::move(task));
  }
  return out.empty() ? "there is no task" : std::string();
}

// Picks tasks at random: the same ones in the same order as llama-perplexity (built with libstdc++) for the same file.
inline void Select(std::vector<Task>& tasks, size_t n, bool hellaswag) {
  if (n == 0u || n > tasks.size()) n = tasks.size();
  if (n == tasks.size() && !hellaswag) return;
  std::mt19937 random(1);
  std::vector<Task> picked;
  picked.reserve(n);
  while (picked.size() < n) {
    size_t i = 0;
    if (hellaswag) {
      // std::uniform_int_distribution gives other numbers with other libraries.
      const auto range = static_cast<uint32_t>(tasks.size());
      uint64_t product = uint64_t{static_cast<uint32_t>(random())} * range;
      if (static_cast<uint32_t>(product) < range) {
        const uint32_t threshold = (0u - range) % range;
        while (static_cast<uint32_t>(product) < threshold) product = uint64_t{static_cast<uint32_t>(random())} * range;
      }
      i = static_cast<size_t>(product >> 32u);
      picked.push_back(std::move(tasks[i]));
      tasks.erase(tasks.begin() + static_cast<std::ptrdiff_t>(i));
    } else {
      const float part = 1.0f / 4294967296.0f * static_cast<float>(random()) * static_cast<float>(tasks.size());
      i = std::min(static_cast<size_t>(part), tasks.size() - 1u);
      picked.push_back(std::move(tasks[i]));
      if (i + 1u != tasks.size()) tasks[i] = std::move(tasks.back());
      tasks.pop_back();
    }
  }
  tasks = std::move(picked);
}

// How to evaluate a task: all answers have the first n_common tokens, and [first, last) of each are scored.
struct Plan {
  size_t n_common = 0;
  std::vector<std::vector<int32_t>> tokens;
  std::vector<std::pair<size_t, size_t>> scored;

  size_t Cells() const {
    size_t n = n_common;
    for (const auto& t : tokens) n += t.size() - n_common;
    return n;
  }
};

// n_opening has the number of tokens of each opening, or is empty. False if an answer has nothing that can be scored.
inline bool MakePlan(std::vector<std::vector<int32_t>> tokens, const std::vector<size_t>& n_opening, Plan& plan) {
  size_t shortest = tokens[0].size();
  for (const auto& t : tokens) shortest = std::min(shortest, t.size());
  size_t common = 0;
  const auto is_same = [&](size_t i) {
    return std::all_of(tokens.begin(), tokens.end(), [&](const auto& t) { return t[i] == tokens[0][i]; });
  };
  while (common < shortest && is_same(common)) ++common;
  plan.scored.clear();
  // Winogrande scores what follows the answer, if that is long enough, and leaves out the last token.
  const bool after_answer = !n_opening.empty() && shortest - common > 3u;
  for (size_t k = 0; k < tokens.size(); ++k) {
    const size_t size = tokens[k].size();
    size_t first = after_answer ? std::max(n_opening[k], common) : common;
    first = std::max<size_t>(first, 1u);  // nothing predicts the first token
    if (first >= size) return false;
    plan.scored.emplace_back(first, !n_opening.empty() && size - first > 1u ? size - 1u : size);
  }
  plan.n_common = common;
  plan.tokens = std::move(tokens);
  return true;
}

// The part of right answers, and the 95 % confidence interval of Wilson.
struct Accuracy {
  double part = 0.0, low = 0.0, high = 1.0;
};

inline Accuracy FindAccuracy(size_t n_right, size_t n) {
  if (n == 0u) return {};
  const double count = static_cast<double>(n), p = static_cast<double>(n_right) / count, z = 1.95996398454;
  const double middle = p + z * z / (2.0 * count), divisor = 1.0 + z * z / count;
  const double half = z * std::sqrt(p * (1.0 - p) / count + z * z / (4.0 * count * count));
  return {p, std::max(0.0, (middle - half) / divisor), std::min(1.0, (middle + half) / divisor)};
}

}  // namespace litenpu::choice
