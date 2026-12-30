#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "llm/json.hpp"

namespace litenpu::llm::jinja {

// Text that remembers which of its bytes a template wrote itself. All others came from outside, such as from a
// message, and keep that mark when a template cuts, joins or replaces text.
class Text {
 public:
  struct Run {
    size_t end;
    bool from_template;
  };

  Text() = default;
  Text(std::string_view bytes, bool from_template) { Append(bytes, from_template); }

  void Append(std::string_view bytes, bool from_template);
  void Append(const Text& other) { Append(other, 0, other.bytes_.size()); }
  void Append(const Text& other, size_t pos, size_t length);
  Text Sub(size_t pos, size_t length) const;
  // Changes ASCII letters only, so all marks stay in place.
  void ToUpper(size_t pos, size_t length);
  void ToLower(size_t pos, size_t length);

  const std::string& Bytes() const noexcept { return bytes_; }
  const std::vector<Run>& Runs() const noexcept { return runs_; }  // in order; neighbors have different marks
  bool AllFromTemplate() const noexcept { return runs_.empty() || (runs_.size() == 1u && runs_[0].from_template); }

 private:
  std::string bytes_;
  std::vector<Run> runs_;
};

// As Python's strftime, in English. seconds counts from 1970.
std::string FormatTime(int64_t seconds, std::string_view format);

struct Variable {
  std::string name;
  Json value;
  bool from_template = false;  // its strings may become control tokens
};

struct Node;

// A template for chat prompts, in the dialect of Hugging Face's transformers: Jinja2 with trim_blocks, lstrip_blocks,
// break and continue, and with tojson, raise_exception and strftime_now. Template inheritance, include and import are
// not supported. Differences from Python: upper and lower change ASCII letters only, and lists have append and pop.
//
// Templates come from downloaded files, so rendering has limits on its steps, its memory and its nesting.
class Template {
 public:
  Template();
  ~Template();
  Template(Template&&) noexcept;
  Template& operator=(Template&&) noexcept;

  bool Parse(std::string_view source, std::string& error);
  // now is the local time that strftime_now shows, in seconds since 1970. Does not change the template, so several
  // threads may render it at once.
  bool Render(const std::vector<Variable>& variables, int64_t now, Text& out, std::string& error) const;

 private:
  std::unique_ptr<Node> root_;
};

}  // namespace litenpu::llm::jinja
