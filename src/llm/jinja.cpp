#include "llm/jinja.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "llm/pre_tokenizer.hpp"
#include "llm/unicode_tables.hpp"

#if defined(_MSC_VER)
#define LITENPU_NOINLINE __declspec(noinline)
#else
#define LITENPU_NOINLINE __attribute__((noinline))
#endif

namespace litenpu::llm::jinja {

void Text::Append(std::string_view bytes, bool from_template) {
  if (bytes.empty()) return;
  bytes_.append(bytes);
  if (runs_.empty() || runs_.back().from_template != from_template) {
    runs_.push_back({bytes_.size(), from_template});
  } else {
    runs_.back().end = bytes_.size();
  }
}

void Text::Append(const Text& other, size_t pos, size_t length) {
  const size_t end = pos + length;
  const auto first = std::upper_bound(other.runs_.begin(), other.runs_.end(), pos,
                                      [](size_t at, const Run& run) { return at < run.end; });
  for (auto run = first; run != other.runs_.end() && pos < end; ++run) {
    const size_t stop = std::min(run->end, end);
    Append(std::string_view(other.bytes_).substr(pos, stop - pos), run->from_template);
    pos = stop;
  }
}

Text Text::Sub(size_t pos, size_t length) const {
  Text t;
  t.Append(*this, pos, length);
  return t;
}

void Text::ToUpper(size_t pos, size_t length) {
  for (size_t i = pos; i < pos + length; ++i) {
    if (bytes_[i] >= 'a' && bytes_[i] <= 'z') bytes_[i] = static_cast<char>(bytes_[i] - 32);
  }
}

void Text::ToLower(size_t pos, size_t length) {
  for (size_t i = pos; i < pos + length; ++i) {
    if (bytes_[i] >= 'A' && bytes_[i] <= 'Z') bytes_[i] = static_cast<char>(bytes_[i] + 32);
  }
}

enum class Kind : uint8_t {
  // Expressions
  Constant, Name, ListLiteral, TupleLiteral, DictLiteral, Attribute, Subscript, Slice, Call, Filter, Test,
  Not, Negate, Plus, And, Or, Add, Subtract, Multiply, Divide, FloorDivide, Modulo, Power, Concat, Compare, Condition,
  // Statements
  Body, Data, Output, If, For, Set, SetBlock, Macro, CallBlock, FilterBlock, With, Break, Continue, Do,
};

namespace {

constexpr size_t kMaxSource = 4u << 20;
constexpr int kMaxHeight = 200;            // of the syntax tree
constexpr int kMaxDepth = 400;             // of nested evaluations, macro calls included
constexpr size_t kMaxStack = size_t{256} << 10;
constexpr uint64_t kMaxSteps = 50000000u;
constexpr size_t kMaxMemory = size_t{256} << 20;
constexpr size_t kMaxText = size_t{64} << 20;

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Type : uint8_t { Undefined, None, Bool, Int, Float, String, List, Tuple, Dict, Namespace, Loop, Callable };

struct List;
struct Dict;
struct Loop;
struct Callable;

// Containers belong to the Interpreter, so lists that contain themselves do no harm.
struct Value {
  Type type = Type::Undefined;
  union {
    bool boolean;
    int64_t integer = 0;
    double number;
    List* list;
    Dict* dict;
    Loop* loop;
    Callable* callable;
  };
  std::shared_ptr<const Text> text;

  static Value None() { return Of(Type::None); }
  static Value Bool(bool b) {
    Value v = Of(Type::Bool);
    v.boolean = b;
    return v;
  }
  static Value Int(int64_t i) {
    Value v = Of(Type::Int);
    v.integer = i;
    return v;
  }
  static Value Float(double d) {
    Value v = Of(Type::Float);
    v.number = d;
    return v;
  }

  bool IsString() const noexcept { return type == Type::String; }
  bool IsInt() const noexcept { return type == Type::Int || type == Type::Bool; }
  bool IsNumber() const noexcept { return IsInt() || type == Type::Float; }
  bool IsList() const noexcept { return type == Type::List || type == Type::Tuple; }
  bool IsDict() const noexcept { return type == Type::Dict || type == Type::Namespace; }
  bool IsUndefined() const noexcept { return type == Type::Undefined; }
  int64_t AsInt() const noexcept { return type == Type::Bool ? (boolean ? 1 : 0) : integer; }
  double AsDouble() const noexcept { return type == Type::Float ? number : static_cast<double>(AsInt()); }
  const std::string& Bytes() const noexcept { return text->Bytes(); }

 private:
  static Value Of(Type t) {
    Value v;
    v.type = t;
    return v;
  }
};

struct List {
  std::vector<Value> items;
};

std::string KeyOf(const Value& v) {
  switch (v.type) {
    case Type::String:
      return "s" + v.Bytes();
    case Type::Bool:
    case Type::Int:
      return "n" + std::to_string(v.AsInt());
    case Type::Float:
      if (v.number == std::floor(v.number) && std::fabs(v.number) < 1e15) {
        return "n" + std::to_string(static_cast<int64_t>(v.number));
      }
      return "n" + DoubleToString(v.number);
    case Type::None:
      return "0";
    case Type::Undefined:
      return "u";
    case Type::Tuple: {
      std::string key = "t";
      for (const Value& item : v.list->items) {
        const std::string part = item.type == Type::Tuple ? throw Error("a dict key is nested too deeply") : KeyOf(item);
        key += std::to_string(part.size()) + ":" + part;
      }
      return key;
    }
    default:
      throw Error("this value cannot be a dict key");
  }
}

struct Dict {
  std::vector<std::pair<Value, Value>> items;
  std::unordered_map<std::string, size_t> index;
  std::shared_ptr<const Text> as_text;  // see Json::has_text

  Value* Find(const std::string& key) {
    const auto it = index.find(key);
    return it == index.end() ? nullptr : &items[it->second].second;
  }
  Value* FindName(const std::string& name) { return Find("s" + name); }
  void Set(const Value& key, const Value& value) {
    const auto place = index.emplace(KeyOf(key), items.size());
    if (place.second) {
      items.emplace_back(key, value);
    } else {
      items[place.first->second].second = value;
    }
  }
  void Erase(const std::string& key) {
    const auto it = index.find(key);
    if (it == index.end()) return;
    const size_t at = it->second;
    index.erase(it);
    items.erase(items.begin() + static_cast<std::ptrdiff_t>(at));
    for (auto& entry : index) {
      if (entry.second > at) --entry.second;
    }
  }
};

struct Loop {
  List* items = nullptr;
  size_t at = 0;
  int depth = 0;
  std::vector<Value> last_changed;
  bool changed_called = false;
};

struct Args {
  std::vector<Value> positional;
  std::vector<std::pair<std::string, Value>> named;

  // Returns null if the caller did not pass the argument.
  const Value* Get(size_t index, std::string_view name) const {
    if (index < positional.size()) return &positional[index];
    for (const auto& [key, value] : named) {
      if (key == name) return &value;
    }
    return nullptr;
  }
};

struct Scope {
  Scope* parent = nullptr;
  std::unordered_map<std::string, Value> variables;
  bool captured = false;  // a macro may look up names here later
};

}  // namespace

struct Node {
  Kind kind = Kind::Body;
  uint32_t line = 0;
  int height = 1;
  std::string name;   // variable, attribute, filter, test, macro or keyword argument
  Value value;        // Constant and Data
  std::vector<std::unique_ptr<Node>> kids;
  std::vector<std::unique_ptr<Node>> args;    // call arguments; a name makes it a keyword argument
  std::vector<std::unique_ptr<Node>> body;    // at most one Body node
  std::vector<std::unique_ptr<Node>> other;   // likewise, for else
  std::vector<std::string> names;             // comparison operators, or macro parameters
  bool flag = false;  // Test: negated. If: has an else. Macro: uses varargs. Args: a starred argument

  Node() = default;
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;
  // Without recursion, to need little stack for a high tree.
  ~Node() {
    std::vector<std::unique_ptr<Node>> rest;
    const auto take = [&rest](Node& n) {
      for (auto* list : {&n.kids, &n.args, &n.body, &n.other}) {
        for (auto& child : *list) {
          if (child != nullptr && child->height > 1) rest.push_back(std::move(child));
        }
      }
    };
    try {
      take(*this);
      while (!rest.empty()) {
        const std::unique_ptr<Node> n = std::move(rest.back());
        rest.pop_back();
        take(*n);
      }
    } catch (const std::bad_alloc&) {
      // What is left is destroyed with recursion.
    }
  }
};

namespace {

// Limits the use of the stack, which a level of nesting needs much more of in some builds than in others. Threads have
// 1 MB of it on Windows, and 512 KB on macOS.
class StackLimit {
 public:
  void Check() const {
    const uintptr_t now = Address();
    if ((now > start_ ? now - start_ : start_ - now) > kMaxStack) throw Error("nested too deeply");
  }

 private:
  static uintptr_t Address() {
#if defined(_MSC_VER) && !defined(__clang__)
    return reinterpret_cast<uintptr_t>(_AddressOfReturnAddress());
#else
    return reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
#endif
  }
  uintptr_t start_ = Address();
};

using NodePtr = std::unique_ptr<Node>;

bool IsSpaceByte(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool IsNameStart(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool IsDigit(char c) { return c >= '0' && c <= '9'; }

// ---------------------------------------------------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------------------------------------------------

enum class Tok : uint8_t { Data, ExprBegin, ExprEnd, BlockBegin, BlockEnd, Name, String, Int, Float, Op, End };

struct Token {
  Tok type;
  uint32_t line;
  std::string text;
  int64_t integer = 0;
  double number = 0.0;
};

class Lexer {
 public:
  explicit Lexer(std::string_view source) {
    // Jinja2 reads all line ends as \n and drops one at the end of the template.
    for (size_t i = 0; i < source.size(); ++i) {
      if (source[i] != '\r') {
        src_ += source[i];
      } else if (i + 1u == source.size() || source[i + 1u] != '\n') {
        src_ += '\n';
      }
    }
    if (!src_.empty() && src_.back() == '\n') src_.pop_back();
  }

  std::vector<Token> Run() {
    while (pos_ < src_.size()) {
      size_t at = src_.find('{', pos_);
      while (at != std::string::npos && (at + 1u >= src_.size() || !IsTagStart(src_[at + 1u]))) at = src_.find('{', at + 1u);
      if (at == std::string::npos) {
        AddData(std::string_view(src_).substr(pos_));
        break;
      }
      Tag(at);
    }
    Add(Tok::End);
    return std::move(tokens_);
  }

 private:
  static bool IsTagStart(char c) { return c == '{' || c == '%' || c == '#'; }

  void Add(Tok type, std::string text = {}) { tokens_.push_back({type, line_, std::move(text)}); }

  void AddData(std::string_view text) {
    if (!text.empty()) Add(Tok::Data, std::string(text));
    CountLines(text);
  }

  void CountLines(std::string_view text) { line_ += static_cast<uint32_t>(std::count(text.begin(), text.end(), '\n')); }

  [[noreturn]] void Fail(const std::string& what) const { throw Error("line " + std::to_string(line_) + ": " + what); }

  bool At(std::string_view text) const { return src_.compare(pos_, text.size(), text) == 0; }

  void Tag(size_t at) {
    const char type = src_[at + 1u];
    std::string_view data = std::string_view(src_).substr(pos_, at - pos_);
    const char mark = at + 2u < src_.size() ? src_[at + 2u] : '\0';
    if (mark == '-') {
      while (!data.empty() && IsSpaceByte(data.back())) data.remove_suffix(1);
    } else if (mark != '+' && type != '{') {
      // lstrip_blocks: spaces between the start of the line and the tag go away.
      const size_t line_start = data.rfind('\n');
      if (line_start != std::string_view::npos || pos_ == 0 || src_[pos_ - 1u] == '\n') {
        const size_t start = line_start == std::string_view::npos ? 0u : line_start + 1u;
        if (std::all_of(data.begin() + static_cast<std::ptrdiff_t>(start), data.end(), IsSpaceByte)) {
          data = data.substr(0, start);
        }
      }
    }
    const std::string_view all = std::string_view(src_).substr(pos_, at - pos_);
    AddData(data);
    CountLines(all.substr(data.size()));
    pos_ = at + 2u + (mark == '-' || mark == '+' ? 1u : 0u);

    if (type == '#') {
      const size_t end = src_.find("#}", pos_);
      if (end == std::string::npos) Fail("a comment has no end");
      CountLines(std::string_view(src_).substr(pos_, end - pos_));
      const char last = end > pos_ ? src_[end - 1u] : '\0';
      pos_ = end + 2u;
      AfterTag(last, true);
      return;
    }
    if (type == '%' && Raw()) return;
    Add(type == '{' ? Tok::ExprBegin : Tok::BlockBegin);
    Inside(type == '{' ? "}}" : "%}", type != '{');
    Add(type == '{' ? Tok::ExprEnd : Tok::BlockEnd);
  }

  // Skips what the end of a tag removes from the text after it.
  void AfterTag(char mark, bool is_block) {
    if (mark == '-') {
      const size_t start = pos_;
      while (pos_ < src_.size() && IsSpaceByte(src_[pos_])) ++pos_;
      CountLines(std::string_view(src_).substr(start, pos_ - start));
    } else if (mark != '+' && is_block && pos_ < src_.size() && src_[pos_] == '\n') {
      ++pos_;
      ++line_;
    }
  }

  void SkipSpace() {
    while (pos_ < src_.size() && IsSpaceByte(src_[pos_])) {
      if (src_[pos_] == '\n') ++line_;
      ++pos_;
    }
  }

  // Reads "name -%}" after spaces. Leaves the position alone if something else is there.
  bool OnlyWord(std::string_view word, char& mark) {
    size_t p = pos_;
    while (p < src_.size() && IsSpaceByte(src_[p])) ++p;
    if (src_.compare(p, word.size(), word) != 0) return false;
    p += word.size();
    while (p < src_.size() && IsSpaceByte(src_[p])) ++p;
    mark = p < src_.size() && (src_[p] == '-' || src_[p] == '+') ? src_[p++] : '\0';
    if (src_.compare(p, 2, "%}") != 0) return false;
    pos_ = p + 2u;
    return true;
  }

  bool Raw() {
    char mark = '\0';
    if (!OnlyWord("raw", mark)) return false;
    AfterTag(mark, true);
    const size_t start = pos_;
    for (size_t at = start; (at = src_.find("{%", at)) != std::string::npos; at += 2u) {
      pos_ = at + 2u;
      const char open = pos_ < src_.size() ? src_[pos_] : '\0';
      if (open == '-' || open == '+') ++pos_;
      if (!OnlyWord("endraw", mark)) continue;
      const size_t after = pos_;
      std::string_view text = std::string_view(src_).substr(start, at - start);
      const size_t line_start = text.rfind('\n');
      if (open == '-') {
        while (!text.empty() && IsSpaceByte(text.back())) text.remove_suffix(1);
      } else if (open != '+' && line_start != std::string_view::npos &&
                 std::all_of(text.begin() + static_cast<std::ptrdiff_t>(line_start), text.end(), IsSpaceByte)) {
        text = text.substr(0, line_start + 1u);
      }
      AddData(text);
      CountLines(std::string_view(src_).substr(start + text.size(), at - start - text.size()));
      pos_ = after;
      AfterTag(mark, true);
      return true;
    }
    Fail("raw has no endraw");
  }

  void Inside(std::string_view close, bool is_block) {
    int brackets = 0;
    for (;;) {
      SkipSpace();
      if (pos_ >= src_.size()) Fail("a tag has no end");
      const char c = src_[pos_];
      if (brackets == 0) {
        const size_t skip = c == '-' || c == '+' ? 1u : 0u;
        if (src_.compare(pos_ + skip, 2, close) == 0) {
          pos_ += skip + 2u;
          AfterTag(skip == 1u ? c : '\0', is_block);
          return;
        }
      }
      if (IsNameStart(c)) {
        const size_t start = pos_;
        while (pos_ < src_.size() && (IsNameStart(src_[pos_]) || IsDigit(src_[pos_]))) ++pos_;
        Add(Tok::Name, src_.substr(start, pos_ - start));
      } else if (IsDigit(c)) {
        Number();
      } else if (c == '\'' || c == '"') {
        String(c);
      } else {
        Operator(brackets);
      }
    }
  }

  void Number() {
    std::string digits;
    bool integer = true;
    const auto take = [&] {
      while (pos_ < src_.size() && (IsDigit(src_[pos_]) || src_[pos_] == '_')) {
        if (src_[pos_] != '_') digits += src_[pos_];
        ++pos_;
      }
    };
    // In "a.0.b" the numbers are attributes.
    const bool attribute = !tokens_.empty() && tokens_.back().type == Tok::Op && tokens_.back().text == ".";
    take();
    if (!attribute && pos_ + 1u < src_.size() && src_[pos_] == '.' && IsDigit(src_[pos_ + 1u])) {
      integer = false;
      digits += src_[pos_++];
      take();
    }
    if (!attribute && pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      const size_t sign = pos_ + 1u < src_.size() && (src_[pos_ + 1u] == '-' || src_[pos_ + 1u] == '+') ? 1u : 0u;
      if (pos_ + 1u + sign < src_.size() && IsDigit(src_[pos_ + 1u + sign])) {
        integer = false;
        digits += src_.substr(pos_, 1u + sign);
        pos_ += 1u + sign;
        take();
      }
    }
    Add(integer ? Tok::Int : Tok::Float, digits);
    if (!integer) {
      (void)ParseDouble(digits, tokens_.back().number);
      return;
    }
    if (digits.size() > 18) Fail("the number is too large");
    for (const char d : digits) tokens_.back().integer = tokens_.back().integer * 10 + (d - '0');
  }

  void String(char quote) {
    std::string text;
    const uint32_t line = line_;
    for (++pos_;; ++pos_) {
      if (pos_ >= src_.size()) Fail("a string has no end");
      char c = src_[pos_];
      if (c == quote) break;
      if (c == '\n') ++line_;
      if (c != '\\' || pos_ + 1u >= src_.size()) {
        text += c;
        continue;
      }
      c = src_[++pos_];
      constexpr std::string_view kFrom = "\\'\"abfnrtv";
      constexpr std::string_view kTo = "\\'\"\a\b\f\n\r\t\v";
      const size_t at = kFrom.find(c);
      const size_t hex = c == 'x' ? 2u : c == 'u' ? 4u : c == 'U' ? 8u : 0u;
      if (at != std::string_view::npos) {
        text += kTo[at];
      } else if (hex > 0) {
        uint32_t cp = 0;
        for (size_t i = 1; i <= hex; ++i) {
          const char d = pos_ + i < src_.size() ? src_[pos_ + i] : '\0';
          constexpr std::string_view kHex = "0123456789abcdef0123456789ABCDEF";
          const size_t digit = d == '\0' ? std::string_view::npos : kHex.find(d);
          if (digit == std::string_view::npos) Fail("bad escape in a string");
          cp = cp * 16u + static_cast<uint32_t>(digit % 16u);
        }
        if (cp > 0x10FFFFu) Fail("bad escape in a string");
        AppendUtf8(cp, text);
        pos_ += hex;
      } else if (c >= '0' && c <= '7') {
        uint32_t cp = 0;
        size_t i = 0;
        for (; i < 3 && pos_ + i < src_.size() && src_[pos_ + i] >= '0' && src_[pos_ + i] <= '7'; ++i) {
          cp = cp * 8u + static_cast<uint32_t>(src_[pos_ + i] - '0');
        }
        AppendUtf8(cp, text);
        pos_ += i - 1u;
      } else if (c == '\n') {
        ++line_;
      } else {
        text += '\\';
        text += c;
      }
    }
    ++pos_;
    Add(Tok::String, std::move(text));
    tokens_.back().line = line;
  }

  void Operator(int& brackets) {
    for (const char* op : {"//", "**", "==", "!=", "<=", ">="}) {
      if (At(op)) {
        Add(Tok::Op, op);
        pos_ += 2u;
        return;
      }
    }
    const char c = src_[pos_];
    if (std::string_view("+-*/%~<>=.,:|()[]{}").find(c) == std::string_view::npos) {
      Fail(std::string("unexpected character ") + c);
    }
    if (c == '(' || c == '[' || c == '{') ++brackets;
    if ((c == ')' || c == ']' || c == '}') && --brackets < 0) Fail(std::string("unexpected ") + c);
    Add(Tok::Op, std::string(1, c));
    ++pos_;
  }

  std::string src_;
  size_t pos_ = 0;
  uint32_t line_ = 1;
  std::vector<Token> tokens_;
};

// ---------------------------------------------------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------------------------------------------------

class Parser {
 public:
  explicit Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

  NodePtr Run() {
    NodePtr root = ParseBody({});
    if (Now().type != Tok::End) Fail("unexpected end tag");
    return root;
  }

 private:
  // Limits how deeply the functions below call each other.
  struct Guard {
    explicit Guard(Parser& p) : parser(p) {
      parser.stack_.Check();
      if (++parser.depth_ > kMaxHeight / 2) parser.Fail("nested too deeply");
    }
    ~Guard() { --parser.depth_; }
    Parser& parser;
  };

  const Token& Now() const { return tokens_[at_]; }
  const Token& Ahead() const { return tokens_[std::min(at_ + 1u, tokens_.size() - 1u)]; }
  [[noreturn]] void Fail(const std::string& what) const {
    throw Error("line " + std::to_string(Now().line) + ": " + what);
  }
  bool IsOp(std::string_view op) const { return Now().type == Tok::Op && Now().text == op; }
  bool IsName(std::string_view name) const { return Now().type == Tok::Name && Now().text == name; }
  bool TakeOp(std::string_view op) {
    if (!IsOp(op)) return false;
    ++at_;
    return true;
  }
  bool TakeName(std::string_view name) {
    if (!IsName(name)) return false;
    ++at_;
    return true;
  }
  void NeedOp(std::string_view op) {
    if (!TakeOp(op)) Fail("expected " + std::string(op));
  }
  std::string NeedName() {
    if (Now().type != Tok::Name) Fail("expected a name");
    return tokens_[at_++].text;
  }
  void NeedBlockEnd() {
    if (Now().type != Tok::BlockEnd) Fail("unexpected " + Now().text + " in a block tag");
    ++at_;
  }

  NodePtr Make(Kind kind) const {
    auto n = std::make_unique<Node>();
    n->kind = kind;
    n->line = Now().line;
    return n;
  }
  // The depth of the tree is limited where it grows, since destroying and evaluating it takes stack space.
  void Add(std::vector<NodePtr>& list, Node& parent, NodePtr child) const {
    parent.height = std::max(parent.height, child->height + 1);
    if (parent.height > kMaxHeight) Fail("nested too deeply");
    list.push_back(std::move(child));
  }
  void AddKid(Node& parent, NodePtr child) const { Add(parent.kids, parent, std::move(child)); }
  NodePtr Unary(Kind kind, NodePtr a) const {
    NodePtr n = Make(kind);
    AddKid(*n, std::move(a));
    return n;
  }
  NodePtr Binary(Kind kind, NodePtr a, NodePtr b) const {
    NodePtr n = Unary(kind, std::move(a));
    AddKid(*n, std::move(b));
    return n;
  }
  NodePtr Constant(Value v) const {
    NodePtr n = Make(Kind::Constant);
    n->value = std::move(v);
    return n;
  }
  static Value TemplateText(std::string_view s) {
    Value v;
    v.type = Type::String;
    v.text = std::make_shared<const Text>(s, true);
    return v;
  }

  // Reads until a block tag with one of these names, and stops at the name.
  NodePtr ParseBody(const std::vector<std::string_view>& ends) {
    const Guard guard(*this);
    NodePtr body = Make(Kind::Body);
    for (;;) {
      switch (Now().type) {
        case Tok::Data: {
          NodePtr data = Make(Kind::Data);
          data->value = TemplateText(Now().text);
          AddKid(*body, std::move(data));
          ++at_;
          break;
        }
        case Tok::ExprBegin: {
          ++at_;
          NodePtr output = Unary(Kind::Output, ParseTuple());
          if (Now().type != Tok::ExprEnd) Fail("unexpected " + Now().text + " in an expression");
          ++at_;
          AddKid(*body, std::move(output));
          break;
        }
        case Tok::BlockBegin: {
          ++at_;
          if (Now().type != Tok::Name) Fail("expected the name of a block");
          if (std::find(ends.begin(), ends.end(), Now().text) != ends.end()) return body;
          if (NodePtr statement = ParseStatement()) AddKid(*body, std::move(statement));
          break;
        }
        default:
          if (!ends.empty()) Fail("a block has no " + std::string(ends.back()));
          return body;
      }
    }
  }

  void ParseBodyInto(std::vector<NodePtr>& list, Node& parent, const std::vector<std::string_view>& ends) {
    Add(list, parent, ParseBody(ends));
  }

  NodePtr ParseStatement() {
    const std::string name = NeedName();
    if (name == "if") return ParseIf();
    if (name == "for") return ParseFor();
    if (name == "set") return ParseSet();
    if (name == "macro") return ParseMacro();
    if (name == "call") return ParseCallBlock();
    if (name == "filter") return ParseFilterBlock();
    if (name == "with") return ParseWith();
    if (name == "generation") {  // marks the model's own text for training
      NeedBlockEnd();
      NodePtr body = ParseBody({"endgeneration"});
      ++at_;
      NeedBlockEnd();
      return body;
    }
    if (name == "break" || name == "continue") {
      if (loops_ == 0) Fail(name + " outside of a loop");
      NodePtr n = Make(name == "break" ? Kind::Break : Kind::Continue);
      NeedBlockEnd();
      return n;
    }
    if (name == "do") {
      NodePtr n = Unary(Kind::Do, ParseTuple());
      NeedBlockEnd();
      return n;
    }
    --at_;
    Fail("unknown or unsupported block " + name);
  }

  // kids are the conditions; body has one node more if there is an else.
  NodePtr ParseIf() {
    NodePtr n = Make(Kind::If);
    for (;;) {
      AddKid(*n, ParseTuple(false));
      NeedBlockEnd();
      ParseBodyInto(n->body, *n, {"elif", "else", "endif"});
      if (TakeName("elif")) continue;
      if (TakeName("else")) {
        NeedBlockEnd();
        n->flag = true;
        ParseBodyInto(n->body, *n, {"endif"});
      }
      ++at_;
      NeedBlockEnd();
      return n;
    }
  }

  // kids: target, items, and the condition if there is one.
  NodePtr ParseFor() {
    NodePtr n = Make(Kind::For);
    AddKid(*n, ParseTarget());
    if (!TakeName("in")) Fail("expected in");
    AddKid(*n, ParseTuple(false));
    if (TakeName("if")) AddKid(*n, ParseExpression());
    if (IsName("recursive")) Fail("recursive loops are not supported");
    NeedBlockEnd();
    ++loops_;
    ParseBodyInto(n->body, *n, {"else", "endfor"});
    --loops_;
    if (TakeName("else")) {
      NeedBlockEnd();
      ParseBodyInto(n->other, *n, {"endfor"});
    }
    ++at_;
    NeedBlockEnd();
    return n;
  }

  // One name, or several names in a tuple.
  NodePtr ParseTarget() {
    const Guard guard(*this);
    NodePtr tuple = Make(Kind::TupleLiteral);
    for (;;) {
      if (TakeOp("(")) {
        AddKid(*tuple, ParseTarget());
        NeedOp(")");
      } else {
        NodePtr n = Make(Kind::Name);
        n->name = NeedName();
        AddKid(*tuple, std::move(n));
      }
      if (!TakeOp(",")) {
        if (tuple->kids.size() == 1u) return std::move(tuple->kids[0]);
        return tuple;
      }
      if (Now().type != Tok::Name && !IsOp("(")) return tuple;
    }
  }

  // kids: target, and the value for Set. The names of a SetBlock's filters are in args.
  NodePtr ParseSet() {
    NodePtr target;
    if (Now().type == Tok::Name && Ahead().type == Tok::Op && Ahead().text == ".") {
      target = Make(Kind::Attribute);
      NodePtr object = Make(Kind::Name);
      object->name = NeedName();
      AddKid(*target, std::move(object));
      NeedOp(".");
      target->name = NeedName();
    } else {
      target = ParseTarget();
    }
    if (TakeOp("=")) {
      NodePtr n = Binary(Kind::Set, std::move(target), ParseTuple());
      NeedBlockEnd();
      return n;
    }
    NodePtr n = Unary(Kind::SetBlock, std::move(target));
    ParseBlockFilters(*n);
    ParseBodyInto(n->body, *n, {"endset"});
    ++at_;
    NeedBlockEnd();
    return n;
  }

  // Reads "| filter | filter" up to the end of the tag, for text that is only known later: kids[0] of the innermost
  // filter is missing until then, so they are kept as separate nodes in args.
  void ParseBlockFilters(Node& n) {
    while (TakeOp("|")) {
      NodePtr filter = Make(Kind::Filter);
      filter->name = NeedName();
      if (IsOp("(")) ParseArguments(*filter);
      Add(n.args, n, std::move(filter));
    }
    NeedBlockEnd();
  }

  NodePtr ParseFilterBlock() {
    NodePtr n = Make(Kind::FilterBlock);
    --at_;
    tokens_[at_].type = Tok::Op;  // the first filter has no | before it
    tokens_[at_].text = "|";
    ParseBlockFilters(*n);
    ParseBodyInto(n->body, *n, {"endfilter"});
    ++at_;
    NeedBlockEnd();
    return n;
  }

  // names are the parameters; kids are the defaults of the last of them.
  void ParseParameters(Node& n) {
    NeedOp("(");
    while (!TakeOp(")")) {
      n.names.push_back(NeedName());
      if (TakeOp("=")) {
        AddKid(n, ParseExpression());
      } else if (!n.kids.empty()) {
        Fail("a parameter without a default follows one with a default");
      }
      if (!IsOp(")")) NeedOp(",");
    }
  }

  void ParseMacroBody(Node& n, std::string_view end) {
    NeedBlockEnd();
    const size_t start = at_;
    const int loops = std::exchange(loops_, 0);
    ParseBodyInto(n.body, n, {end});
    loops_ = loops;
    for (size_t i = start; i < at_; ++i) {
      if (tokens_[i].type == Tok::Name && (tokens_[i].text == "varargs" || tokens_[i].text == "kwargs")) n.flag = true;
    }
    ++at_;
    NeedBlockEnd();
  }

  NodePtr ParseMacro() {
    NodePtr n = Make(Kind::Macro);
    n->name = NeedName();
    ParseParameters(*n);
    ParseMacroBody(*n, "endmacro");
    return n;
  }

  // args holds the call; the node itself is the macro behind caller().
  NodePtr ParseCallBlock() {
    NodePtr n = Make(Kind::CallBlock);
    n->name = "caller";
    if (IsOp("(")) ParseParameters(*n);
    NodePtr call = ParseExpression();
    if (call->kind != Kind::Call) Fail("expected a call");
    Add(n->args, *n, std::move(call));
    ParseMacroBody(*n, "endcall");
    return n;
  }

  // names and kids are the variables and their values.
  NodePtr ParseWith() {
    NodePtr n = Make(Kind::With);
    while (Now().type != Tok::BlockEnd) {
      n->names.push_back(NeedName());
      NeedOp("=");
      AddKid(*n, ParseExpression());
      if (Now().type != Tok::BlockEnd) NeedOp(",");
    }
    NeedBlockEnd();
    ParseBodyInto(n->body, *n, {"endwith"});
    ++at_;
    NeedBlockEnd();
    return n;
  }

  bool AtTupleEnd() const {
    const Tok t = Now().type;
    return t == Tok::ExprEnd || t == Tok::BlockEnd || t == Tok::End || IsOp(")");
  }

  // An expression, or several with commas between them.
  NodePtr ParseTuple(bool conditions = true) {
    const auto item = [&] { return conditions ? ParseExpression() : ParseOr(); };
    NodePtr first = item();
    if (!IsOp(",")) return first;
    NodePtr tuple = Unary(Kind::TupleLiteral, std::move(first));
    while (TakeOp(",") && !AtTupleEnd()) AddKid(*tuple, item());
    return tuple;
  }

  NodePtr ParseExpression() {
    const Guard guard(*this);
    NodePtr value = ParseOr();
    // "a if b else c if d else e" nests to the right.
    if (!TakeName("if")) return value;
    NodePtr n = Make(Kind::Condition);
    AddKid(*n, ParseOr());
    AddKid(*n, std::move(value));
    if (TakeName("else")) AddKid(*n, ParseExpression());
    return n;
  }

  NodePtr ParseOr() {
    NodePtr left = ParseAnd();
    while (TakeName("or")) left = Binary(Kind::Or, std::move(left), ParseAnd());
    return left;
  }

  NodePtr ParseAnd() {
    NodePtr left = ParseNot();
    while (TakeName("and")) left = Binary(Kind::And, std::move(left), ParseNot());
    return left;
  }

  NodePtr ParseNot() {
    if (!IsName("not")) return ParseCompare();
    const Guard guard(*this);
    ++at_;
    return Unary(Kind::Not, ParseNot());
  }

  NodePtr ParseCompare() {
    NodePtr left = ParseAdd();
    NodePtr n;
    for (;;) {
      std::string op;
      if (Now().type == Tok::Op) {
        for (const char* known : {"==", "!=", "<", "<=", ">", ">="}) {
          if (Now().text == known) op = known;
        }
        if (op.empty()) break;
        ++at_;
      } else if (TakeName("in")) {
        op = "in";
      } else if (IsName("not") && Ahead().type == Tok::Name && Ahead().text == "in") {
        at_ += 2u;
        op = "not in";
      } else {
        break;
      }
      if (n == nullptr) n = Unary(Kind::Compare, std::move(left));
      n->names.push_back(op);
      AddKid(*n, ParseAdd());
    }
    return n != nullptr ? std::move(n) : std::move(left);
  }

  NodePtr ParseAdd() {
    NodePtr left = ParseConcat();
    for (;;) {
      if (TakeOp("+")) {
        left = Binary(Kind::Add, std::move(left), ParseConcat());
      } else if (TakeOp("-")) {
        left = Binary(Kind::Subtract, std::move(left), ParseConcat());
      } else {
        return left;
      }
    }
  }

  NodePtr ParseConcat() {
    NodePtr first = ParseMultiply();
    if (!IsOp("~")) return first;
    NodePtr n = Unary(Kind::Concat, std::move(first));
    while (TakeOp("~")) AddKid(*n, ParseMultiply());
    return n;
  }

  NodePtr ParseMultiply() {
    NodePtr left = ParsePower();
    for (;;) {
      Kind kind;
      if (IsOp("*")) {
        kind = Kind::Multiply;
      } else if (IsOp("/")) {
        kind = Kind::Divide;
      } else if (IsOp("//")) {
        kind = Kind::FloorDivide;
      } else if (IsOp("%")) {
        kind = Kind::Modulo;
      } else {
        return left;
      }
      ++at_;
      left = Binary(kind, std::move(left), ParsePower());
    }
  }

  NodePtr ParsePower() {
    NodePtr left = ParseUnary(true);
    while (TakeOp("**")) left = Binary(Kind::Power, std::move(left), ParseUnary(true));
    return left;
  }

  NodePtr ParseUnary(bool with_filters) {
    const Guard guard(*this);
    NodePtr n;
    if (TakeOp("-")) {
      n = Unary(Kind::Negate, ParseUnary(false));
    } else if (TakeOp("+")) {
      n = Unary(Kind::Plus, ParseUnary(false));
    } else {
      n = ParsePrimary();
    }
    n = ParsePostfix(std::move(n));
    return with_filters ? ParseFilters(std::move(n)) : std::move(n);
  }

  NodePtr ParsePrimary() {
    const Token& t = Now();
    switch (t.type) {
      case Tok::Name: {
        const std::string& s = t.text;
        NodePtr n;
        if (s == "true" || s == "True" || s == "false" || s == "False") {
          n = Constant(Value::Bool(s[0] == 't' || s[0] == 'T'));
        } else if (s == "none" || s == "None") {
          n = Constant(Value::None());
        } else {
          for (const char* word : {"if", "else", "elif", "and", "or", "not", "in", "is"}) {
            if (s == word) Fail("unexpected " + s);
          }
          n = Make(Kind::Name);
          n->name = s;
        }
        ++at_;
        return n;
      }
      case Tok::String: {
        std::string text;
        while (Now().type == Tok::String) text += tokens_[at_++].text;
        return Constant(TemplateText(text));
      }
      case Tok::Int:
        return Constant(Value::Int(tokens_[at_++].integer));
      case Tok::Float:
        return Constant(Value::Float(tokens_[at_++].number));
      case Tok::Op:
        if (TakeOp("(")) {
          if (TakeOp(")")) return Make(Kind::TupleLiteral);
          NodePtr n = ParseTuple();
          NeedOp(")");
          return n;
        }
        if (TakeOp("[")) {
          NodePtr n = Make(Kind::ListLiteral);
          while (!TakeOp("]")) {
            AddKid(*n, ParseExpression());
            if (!IsOp("]")) NeedOp(",");
          }
          return n;
        }
        if (TakeOp("{")) {
          NodePtr n = Make(Kind::DictLiteral);
          while (!TakeOp("}")) {
            AddKid(*n, ParseExpression());
            NeedOp(":");
            AddKid(*n, ParseExpression());
            if (!IsOp("}")) NeedOp(",");
          }
          return n;
        }
        break;
      default:
        break;
    }
    Fail(t.text.empty() ? "an expression is missing" : "unexpected " + t.text);
  }

  NodePtr ParsePostfix(NodePtr n) {
    for (;;) {
      if (TakeOp(".")) {
        NodePtr a = Unary(Now().type == Tok::Int ? Kind::Subscript : Kind::Attribute, std::move(n));
        if (Now().type == Tok::Int) {
          AddKid(*a, Constant(Value::Int(tokens_[at_++].integer)));
        } else {
          a->name = NeedName();
        }
        n = std::move(a);
      } else if (TakeOp("[")) {
        n = ParseSubscript(std::move(n));
      } else if (IsOp("(")) {
        n = ParseCall(std::move(n));
      } else {
        return n;
      }
    }
  }

  // kids of a Slice: object, start, stop, step. A missing one is the constant none.
  NodePtr ParseSubscript(NodePtr object) {
    const auto part = [&] { return IsOp(":") || IsOp("]") ? Constant(Value::None()) : ParseExpression(); };
    NodePtr first = part();
    if (!IsOp(":")) {
      if (IsOp("]") && first->kind == Kind::Constant && first->value.type == Type::None && tokens_[at_ - 1u].text == "[") {
        Fail("an index is missing");
      }
      NeedOp("]");
      return Binary(Kind::Subscript, std::move(object), std::move(first));
    }
    ++at_;
    NodePtr n = Binary(Kind::Slice, std::move(object), std::move(first));
    AddKid(*n, part());
    AddKid(*n, TakeOp(":") ? part() : Constant(Value::None()));
    NeedOp("]");
    return n;
  }

  NodePtr ParseCall(NodePtr callee) {
    NodePtr n = Unary(Kind::Call, std::move(callee));
    ParseArguments(*n);
    return n;
  }

  void ParseArguments(Node& n) {
    NeedOp("(");
    bool named = false;
    while (!TakeOp(")")) {
      NodePtr arg = Make(Kind::Body);  // only its name, flag and kid are used
      if (TakeOp("*")) {
        arg->flag = true;
      } else if (Now().type == Tok::Name && Ahead().type == Tok::Op && Ahead().text == "=") {
        arg->name = NeedName();
        ++at_;
        named = true;
      } else if (named) {
        Fail("a positional argument follows a named one");
      }
      AddKid(*arg, ParseExpression());
      Add(n.args, n, std::move(arg));
      if (!IsOp(")")) NeedOp(",");
    }
  }

  NodePtr ParseFilters(NodePtr n) {
    for (;;) {
      if (TakeOp("|")) {
        n = Unary(Kind::Filter, std::move(n));
        n->name = NeedName();
        if (IsOp("(")) ParseArguments(*n);
      } else if (TakeName("is")) {
        const bool negated = TakeName("not");
        n = Unary(Kind::Test, std::move(n));
        n->flag = negated;
        n->name = NeedName();
        if (IsOp("(")) {
          ParseArguments(*n);
        } else if (StartsTestArgument()) {
          NodePtr arg = Make(Kind::Body);
          AddKid(*arg, ParsePostfix(ParsePrimary()));
          Add(n->args, *n, std::move(arg));
        }
      } else if (IsOp("(")) {
        n = ParseCall(std::move(n));
      } else {
        return n;
      }
    }
  }

  // As in "x is divisibleby 3".
  bool StartsTestArgument() const {
    switch (Now().type) {
      case Tok::Name:
        for (const char* word : {"else", "or", "and", "is", "if", "in", "not", "recursive"}) {
          if (Now().text == word) return false;
        }
        return true;
      case Tok::String:
      case Tok::Int:
      case Tok::Float:
        return true;
      default:
        return IsOp("[") || IsOp("{");
    }
  }

  std::vector<Token> tokens_;
  size_t at_ = 0;
  int depth_ = 0;
  StackLimit stack_;
  int loops_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------------------------------------------------

unicode::CharClass ClassOf(uint32_t cp) {
  const auto it = std::upper_bound(std::begin(unicode::kClassRanges), std::end(unicode::kClassRanges), (cp << 4) | 15u);
  return static_cast<unicode::CharClass>(*(it - 1) & 15u);
}

// The same characters as Python's str.isspace.
bool IsSpace(uint32_t cp) {
  return (cp >= 9u && cp <= 13u) || (cp >= 28u && cp <= 32u) || cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
         (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu ||
         cp == 0x3000u;
}

// An error may quote a template, whose bytes need not be UTF-8.
std::string ValidUtf8(std::string_view s) {
  std::string out;
  for (size_t pos = 0; pos < s.size();) {
    uint32_t cp = 0;
    size_t length = 0;
    DecodeUtf8(s, pos, cp, length);
    if (length == 1u && static_cast<unsigned char>(s[pos]) >= 0x80u) {
      out += '?';
    } else {
      out.append(s.substr(pos, length));
    }
    pos += length;
  }
  return out;
}

struct Char {
  size_t pos;
  size_t length;
  uint32_t cp;
};

std::vector<Char> Chars(std::string_view s) {
  std::vector<Char> chars;
  chars.reserve(s.size());
  for (size_t pos = 0; pos < s.size();) {
    Char c{pos, 0, 0};
    DecodeUtf8(s, pos, c.cp, c.length);
    pos += c.length;
    chars.push_back(c);
  }
  return chars;
}

size_t CountChars(std::string_view s) {
  size_t n = 0;
  for (size_t pos = 0; pos < s.size(); ++n) {
    if (static_cast<unsigned char>(s[pos]) < 0x80u) {
      ++pos;
      continue;
    }
    uint32_t cp = 0;
    size_t length = 0;
    DecodeUtf8(s, pos, cp, length);
    pos += length;
  }
  return n;
}

const char* TypeName(Type t) {
  switch (t) {
    case Type::Undefined: return "an undefined value";
    case Type::None: return "none";
    case Type::Bool: return "a boolean";
    case Type::Int: return "an integer";
    case Type::Float: return "a float";
    case Type::String: return "a string";
    case Type::List: return "a list";
    case Type::Tuple: return "a tuple";
    case Type::Dict: return "a dict";
    case Type::Namespace: return "a namespace";
    case Type::Loop: return "a loop";
    case Type::Callable: return "a function";
  }
  return "";
}

struct Callable {
  const Node* macro = nullptr;  // null for a method or a global function
  Scope* scope = nullptr;       // where the macro was defined
  std::string name;
  Value self;                   // of a method; undefined for a global function
  Value caller;                 // of a call block
};

struct FormatSpec {
  std::string fill = " ";
  char align = '\0';  // < > ^ =, or none for the default of the type
  bool plus = false;
  bool comma = false;
  int64_t width = 0;
  int64_t precision = -1;
  char type = '\0';
};

struct Civil {
  int64_t year;
  int month, day, hour, minute, second, weekday, yearday;  // month from 1, weekday from Sunday = 0, yearday from 1
};

Civil ToCivil(int64_t seconds) {
  int64_t days = seconds / 86400;
  int64_t rest = seconds % 86400;
  if (rest < 0) {
    rest += 86400;
    --days;
  }
  Civil c{};
  c.hour = static_cast<int>(rest / 3600);
  c.minute = static_cast<int>(rest / 60 % 60);
  c.second = static_cast<int>(rest % 60);
  c.weekday = static_cast<int>(((days + 4) % 7 + 7) % 7);
  c.year = 1970;
  const auto length = [](int64_t y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 ? 366 : 365; };
  c.year += days / 146097 * 400;
  days %= 146097;
  while (days < 0) days += length(--c.year);
  while (days >= length(c.year)) days -= length(c.year++);
  c.yearday = static_cast<int>(days) + 1;
  const int february = length(c.year) == 366 ? 29 : 28;
  const int months[] = {31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  c.month = 1;
  while (days >= months[c.month - 1]) days -= months[c.month++ - 1];
  c.day = static_cast<int>(days) + 1;
  return c;
}

std::string Padded(int64_t value, size_t width, char fill = '0') {
  std::string s = std::to_string(value);
  return s.size() < width ? std::string(width - s.size(), fill) + s : s;
}

}  // namespace

std::string FormatTime(int64_t seconds, std::string_view format) {
  static const char* const kDays[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
  static const char* const kMonths[] = {"January", "February", "March",     "April",   "May",      "June",
                                        "July",    "August",   "September", "October", "November", "December"};
  const Civil t = ToCivil(seconds);
  const int hour12 = t.hour % 12 == 0 ? 12 : t.hour % 12;
  std::string out;
  for (size_t i = 0; i < format.size(); ++i) {
    if (format[i] != '%' || i + 1u == format.size()) {
      out += format[i];
      continue;
    }
    const bool bare = format[i + 1u] == '-' && i + 2u < format.size();  // %-d: without a leading zero
    i += bare ? 2u : 1u;
    const auto number = [&](int64_t value, size_t width) { out += bare ? std::to_string(value) : Padded(value, width); };
    switch (format[i]) {
      case 'a': out += std::string_view(kDays[t.weekday]).substr(0, 3); break;
      case 'A': out += kDays[t.weekday]; break;
      case 'b':
      case 'h': out += std::string_view(kMonths[t.month - 1]).substr(0, 3); break;
      case 'B': out += kMonths[t.month - 1]; break;
      case 'd': number(t.day, 2); break;
      case 'D': out += FormatTime(seconds, "%m/%d/%y"); break;
      case 'e': out += Padded(t.day, 2, ' '); break;
      case 'F': out += FormatTime(seconds, "%Y-%m-%d"); break;
      case 'H': number(t.hour, 2); break;
      case 'I': number(hour12, 2); break;
      case 'j': number(t.yearday, 3); break;
      case 'm': number(t.month, 2); break;
      case 'M': number(t.minute, 2); break;
      case 'n': out += '\n'; break;
      case 'p': out += t.hour < 12 ? "AM" : "PM"; break;
      case 'R': out += FormatTime(seconds, "%H:%M"); break;
      case 'S': number(t.second, 2); break;
      case 't': out += '\t'; break;
      case 'T': out += FormatTime(seconds, "%H:%M:%S"); break;
      case 'u': out += std::to_string(t.weekday == 0 ? 7 : t.weekday); break;
      case 'w': out += std::to_string(t.weekday); break;
      case 'y': number((t.year % 100 + 100) % 100, 2); break;
      case 'Y': out += std::to_string(t.year); break;
      case '%': out += '%'; break;
      default: throw Error(std::string("unsupported time format %") + format[i]);
    }
  }
  return out;
}

namespace {

bool Fits(double d) { return d > -9.2e18 && d < 9.2e18; }

class Interpreter {
 public:
  explicit Interpreter(int64_t now) : now_(now) {
    for (const char* name : {"raise_exception", "strftime_now", "namespace", "dict", "range"}) {
      Callable* c = New(callables_);
      c->name = name;
      root_.variables[name] = Of(c);
    }
  }

  Text Run(const Node& root, const std::vector<Variable>& variables) {
    for (const Variable& v : variables) root_.variables[v.name] = FromJson(v.value, v.from_template);
    Text out;
    out_ = &out;
    (void)Exec(root, root_);
    return out;
  }

  uint32_t Line() const noexcept { return line_; }

 private:
  enum class Flow : uint8_t { Normal, Break, Continue };

  // ----- Values -----

  template <typename T>
  T* New(std::vector<std::unique_ptr<T>>& owner) {
    Charge(sizeof(T));
    owner.push_back(std::make_unique<T>());
    return owner.back().get();
  }

  static Value Of(List* list, bool tuple = false) {
    Value v;
    v.type = tuple ? Type::Tuple : Type::List;
    v.list = list;
    return v;
  }
  static Value Of(Dict* dict) {
    Value v;
    v.type = Type::Dict;
    v.dict = dict;
    return v;
  }
  static Value Of(Callable* callable) {
    Value v;
    v.type = Type::Callable;
    v.callable = callable;
    return v;
  }
  Value NewList(std::vector<Value> items, bool tuple = false) {
    Charge(items.size() * sizeof(Value));
    List* list = New(lists_);
    list->items = std::move(items);
    return Of(list, tuple);
  }
  Value Of(Text text) {
    const size_t size = text.Bytes().size();
    Charge(size);
    Value v;
    v.type = Type::String;
    v.text = std::shared_ptr<const Text>(new Text(std::move(text)), [this, size](const Text* t) {
      memory_ -= size;
      delete t;
    });
    return v;
  }
  Value Of(std::string_view s) { return Of(Text(s, true)); }

  void Step(size_t n = 1) {
    steps_ += n;
    if (steps_ > kMaxSteps) throw Error("the template takes too many steps");
  }
  void Charge(size_t bytes) {
    Step(bytes / 64u);
    memory_ += bytes;
    if (memory_ > kMaxMemory) throw Error("the template needs too much memory");
  }
  // Call before building text of this size.
  void CheckText(uint64_t size) {
    if (size > kMaxText) throw Error("the template makes a text that is too long");
    Step(static_cast<size_t>(size / 64u));
  }

  struct Depth {
    explicit Depth(Interpreter& i) : depth(i.depth_) {
      if (depth >= kMaxDepth) throw Error("nested too deeply");
      i.stack_.Check();
      ++depth;
    }
    ~Depth() { --depth; }
    int& depth;
  };

  // A role may be part of a control token, as in '<|' + message.role + '|>'. Only well-known ones may.
  static bool IsKnownRole(const std::string& key, const Json& value) {
    if (key != "role" || !value.IsString()) return false;
    for (const char* role : {"system", "user", "assistant", "tool", "developer", "function", "ipython", "model"}) {
      if (value.string == role) return true;
    }
    return false;
  }

  Value FromJson(const Json& j, bool from_template) {
    switch (j.type) {
      case Json::Type::Null:
        return Value::None();
      case Json::Type::Bool:
        return Value::Bool(j.boolean);
      case Json::Type::Int:
        return Value::Int(j.integer);
      case Json::Type::Float:
        return Value::Float(j.number);
      case Json::Type::String:
        return Of(Text(j.string, from_template));
      case Json::Type::Array: {
        std::vector<Value> items;
        items.reserve(j.array.size());
        for (const Json& item : j.array) items.push_back(FromJson(item, from_template));
        return NewList(std::move(items));
      }
      case Json::Type::Object: {
        Dict* dict = NewDict();
        for (const auto& [key, item] : j.object) {
          Put(dict, Of(Text(key, from_template)), FromJson(item, from_template || IsKnownRole(key, item)));
        }
        if (j.has_text) dict->as_text = Of(Text(j.string, from_template)).text;
        return Of(dict);
      }
    }
    return {};
  }

  Dict* NewDict() { return New(dicts_); }
  void Put(Dict* dict, const Value& key, const Value& value) {
    Charge(4u * sizeof(Value));
    dict->Set(key, value);
  }

  // Null if v is neither a string nor stands for one.
  static const Text* AsText(const Value& v) {
    if (v.type == Type::String) return v.text.get();
    if (v.type == Type::Dict) return v.dict->as_text.get();
    return nullptr;
  }
  static const Text& NeedText(const Value& v, const char* what) {
    const Text* text = AsText(v);
    if (text == nullptr) throw Error(std::string(what) + " needs a string, not " + TypeName(v.type));
    return *text;
  }
  static int64_t NeedInt(const Value& v, const char* what) {
    if (!v.IsInt()) throw Error(std::string(what) + " needs an integer, not " + TypeName(v.type));
    return v.AsInt();
  }

  static bool IsTrue(const Value& v) {
    switch (v.type) {
      case Type::Undefined:
      case Type::None:
        return false;
      case Type::Bool:
        return v.boolean;
      case Type::Int:
        return v.integer != 0;
      case Type::Float:
        return v.number != 0.0;
      case Type::String:
        return !v.Bytes().empty();
      case Type::List:
      case Type::Tuple:
        return !v.list->items.empty();
      case Type::Dict:
        return !v.dict->items.empty();
      default:
        return true;
    }
  }

  // What Python's str gives.
  Text ToText(const Value& v) {
    Text out;
    AppendText(out, v);
    return out;
  }
  void AppendText(Text& out, const Value& v) {
    if (const Text* text = AsText(v)) {
      CheckText(out.Bytes().size() + text->Bytes().size());
      out.Append(*text);
    } else if (v.type != Type::Undefined) {
      AppendRepr(out, v);
    }
  }

  void AppendRepr(Text& out, const Value& v) {
    const Depth depth(*this);
    Step();
    CheckText(out.Bytes().size());
    switch (v.type) {
      case Type::Undefined:
        out.Append("Undefined", true);
        break;
      case Type::None:
        out.Append("None", true);
        break;
      case Type::Bool:
        out.Append(v.boolean ? "True" : "False", true);
        break;
      case Type::Int:
        out.Append(std::to_string(v.integer), true);
        break;
      case Type::Float:
        out.Append(DoubleToString(v.number), true);
        break;
      case Type::String:
        AppendQuoted(out, *v.text);
        break;
      case Type::List:
      case Type::Tuple: {
        const bool tuple = v.type == Type::Tuple;
        out.Append(tuple ? "(" : "[", true);
        for (size_t i = 0; i < v.list->items.size(); ++i) {
          if (i > 0) out.Append(", ", true);
          AppendRepr(out, v.list->items[i]);
        }
        if (tuple && v.list->items.size() == 1u) out.Append(",", true);
        out.Append(tuple ? ")" : "]", true);
        break;
      }
      case Type::Dict: {
        out.Append("{", true);
        bool first = true;
        for (const auto& [key, value] : v.dict->items) {
          if (!first) out.Append(", ", true);
          first = false;
          AppendRepr(out, key);
          out.Append(": ", true);
          AppendRepr(out, value);
        }
        out.Append("}", true);
        break;
      }
      default:
        throw Error(std::string("cannot show ") + TypeName(v.type) + " as text");
    }
  }

  // Calls fn(bytes, from_template) for each character.
  template <typename Fn>
  static void ForEachChar(const Text& text, Fn&& fn) {
    const std::string_view s = text.Bytes();
    size_t run = 0;
    for (size_t pos = 0; pos < s.size();) {
      uint32_t cp = 0;
      size_t length = 0;
      DecodeUtf8(s, pos, cp, length);
      while (text.Runs()[run].end <= pos) ++run;
      fn(s.substr(pos, length), cp, text.Runs()[run].from_template);
      pos += length;
    }
  }

  static std::string Hex(uint32_t value, size_t width) {
    std::string s(width, '0');
    for (size_t i = width; i-- > 0; value >>= 4) s[i] = "0123456789abcdef"[value & 15u];
    return s;
  }

  static void AppendQuoted(Text& out, const Text& text) {
    const std::string& s = text.Bytes();
    const char quote = s.find('\'') != std::string::npos && s.find('"') == std::string::npos ? '"' : '\'';
    out.Append(std::string_view(&quote, 1), true);
    ForEachChar(text, [&](std::string_view bytes, uint32_t cp, bool mark) {
      const char c = bytes[0];
      if (c == quote || c == '\\') {
        out.Append(std::string("\\") + c, mark);
      } else if (c == '\n' || c == '\r' || c == '\t') {
        out.Append(c == '\n' ? "\\n" : c == '\r' ? "\\r" : "\\t", mark);
      } else if (c != ' ' && (ClassOf(cp) == unicode::CharClass::Space || ClassOf(cp) == unicode::CharClass::Other ||
                              cp < 0x20u)) {
        out.Append(cp < 0x100u ? "\\x" + Hex(cp, 2) : cp < 0x10000u ? "\\u" + Hex(cp, 4) : "\\U" + Hex(cp, 8), mark);
      } else {
        out.Append(bytes, mark);
      }
    });
    out.Append(std::string_view(&quote, 1), true);
  }

  struct JsonStyle {
    std::string indent;
    bool multiline = false;
    Text item = Text(", ", true);
    Text colon = Text(": ", true);
    bool ensure_ascii = false;
    bool sort_keys = false;
  };

  static void AppendJsonString(Text& out, const Text& text, bool ensure_ascii) {
    out.Append("\"", true);
    ForEachChar(text, [&](std::string_view bytes, uint32_t cp, bool mark) {
      constexpr std::string_view kFrom = "\"\\\b\f\n\r\t";
      constexpr std::string_view kTo = "\"\\bfnrt";
      const size_t at = bytes.size() == 1u ? kFrom.find(bytes[0]) : std::string_view::npos;
      if (at != std::string_view::npos) {
        out.Append(std::string("\\") + kTo[at], mark);
      } else if (cp < 0x20u || (ensure_ascii && cp >= 0x7Fu && cp < 0x10000u)) {
        out.Append(cp == 0x7Fu ? std::string("\x7F") : "\\u" + Hex(cp, 4), mark);
      } else if (ensure_ascii && cp >= 0x10000u) {
        out.Append("\\u" + Hex(0xD800u + ((cp - 0x10000u) >> 10), 4) + "\\u" + Hex(0xDC00u + (cp & 0x3FFu), 4), mark);
      } else {
        out.Append(bytes, mark);
      }
    });
    out.Append("\"", true);
  }

  void AppendJson(Text& out, const Value& v, const JsonStyle& style, size_t level) {
    const Depth depth(*this);
    Step();
    CheckText(out.Bytes().size());
    const auto new_line = [&](size_t at_level) {
      if (!style.multiline) return;
      out.Append("\n", true);
      for (size_t i = 0; i < at_level; ++i) out.Append(style.indent, true);
    };
    switch (v.type) {
      case Type::None:
        out.Append("null", true);
        break;
      case Type::Bool:
        out.Append(v.boolean ? "true" : "false", true);
        break;
      case Type::Int:
      case Type::Float:
        if (v.type == Type::Float && !std::isfinite(v.number)) {
          out.Append(std::isnan(v.number) ? "NaN" : v.number < 0 ? "-Infinity" : "Infinity", true);
        } else {
          AppendRepr(out, v);
        }
        break;
      case Type::String:
        AppendJsonString(out, *v.text, style.ensure_ascii);
        break;
      case Type::List:
      case Type::Tuple:
        out.Append("[", true);
        for (size_t i = 0; i < v.list->items.size(); ++i) {
          if (i > 0) out.Append(style.item);
          new_line(level + 1u);
          AppendJson(out, v.list->items[i], style, level + 1u);
        }
        if (!v.list->items.empty()) new_line(level);
        out.Append("]", true);
        break;
      case Type::Dict:
      case Type::Namespace: {
        std::vector<std::pair<Value, Value>> items = v.dict->items;
        if (style.sort_keys) {
          std::stable_sort(items.begin(), items.end(),
                           [&](const auto& a, const auto& b) { return Less(a.first, b.first); });
        }
        out.Append("{", true);
        for (size_t i = 0; i < items.size(); ++i) {
          if (i > 0) out.Append(style.item);
          new_line(level + 1u);
          if (items[i].first.IsString()) {
            AppendJson(out, items[i].first, style, level);
          } else {
            out.Append("\"", true);
            AppendJson(out, items[i].first, style, level);
            out.Append("\"", true);
          }
          out.Append(style.colon);
          AppendJson(out, items[i].second, style, level + 1u);
        }
        if (!items.empty()) new_line(level);
        out.Append("}", true);
        break;
      }
      default:
        throw Error(std::string("cannot write ") + TypeName(v.type) + " as JSON");
    }
  }

  bool Equal(const Value& a, const Value& b) {
    const Depth depth(*this);
    Step();
    if (a.IsNumber() && b.IsNumber()) {
      return a.IsInt() && b.IsInt() ? a.AsInt() == b.AsInt() : a.AsDouble() == b.AsDouble();
    }
    if (a.type != b.type) return false;
    switch (a.type) {
      case Type::Undefined:
      case Type::None:
        return true;
      case Type::String:
        return a.Bytes() == b.Bytes();
      case Type::List:
      case Type::Tuple:
        if (a.list == b.list) return true;
        if (a.list->items.size() != b.list->items.size()) return false;
        for (size_t i = 0; i < a.list->items.size(); ++i) {
          if (!Equal(a.list->items[i], b.list->items[i])) return false;
        }
        return true;
      case Type::Dict:
        if (a.dict == b.dict) return true;
        if (a.dict->items.size() != b.dict->items.size()) return false;
        for (const auto& [key, value] : a.dict->items) {
          const Value* other = b.dict->Find(KeyOf(key));
          if (other == nullptr || !Equal(value, *other)) return false;
        }
        return true;
      default:
        return IsSame(a, b);
    }
  }

  static bool IsSame(const Value& a, const Value& b) {
    if (a.type != b.type) return false;
    switch (a.type) {
      case Type::Undefined:
      case Type::None:
        return true;
      case Type::Bool:
        return a.boolean == b.boolean;
      case Type::Int:
        return a.integer == b.integer;
      case Type::Float:
        return a.number == b.number;
      case Type::String:
        return a.text == b.text || a.Bytes() == b.Bytes();
      case Type::List:
      case Type::Tuple:
        return a.list == b.list;
      case Type::Dict:
      case Type::Namespace:
        return a.dict == b.dict;
      case Type::Loop:
        return a.loop == b.loop;
      case Type::Callable:
        return a.callable == b.callable;
    }
    return false;
  }

  bool Less(const Value& a, const Value& b) {
    const Depth depth(*this);
    Step();
    if (a.IsNumber() && b.IsNumber()) {
      return a.IsInt() && b.IsInt() ? a.AsInt() < b.AsInt() : a.AsDouble() < b.AsDouble();
    }
    if (a.IsString() && b.IsString()) return a.Bytes() < b.Bytes();
    if (a.IsList() && a.type == b.type) {
      const auto& x = a.list->items;
      const auto& y = b.list->items;
      for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
        if (!Equal(x[i], y[i])) return Less(x[i], y[i]);
      }
      return x.size() < y.size();
    }
    throw Error(std::string("cannot compare ") + TypeName(a.type) + " with " + TypeName(b.type));
  }

  bool Contains(const Value& container, const Value& item) {
    switch (container.type) {
      case Type::String:
        Step(container.Bytes().size() / 64u);
        return container.Bytes().find(NeedText(item, "in").Bytes()) != std::string::npos;
      case Type::Undefined:
        return false;
      case Type::List:
      case Type::Tuple:
        return std::any_of(container.list->items.begin(), container.list->items.end(),
                           [&](const Value& v) { return Equal(v, item); });
      case Type::Dict:
        return container.dict->Find(KeyOf(item)) != nullptr;
      default:
        throw Error(std::string("in does not work with ") + TypeName(container.type));
    }
  }

  // The items a loop goes through.
  Value ToList(const Value& v) {
    switch (v.type) {
      case Type::Undefined:
        return NewList({});
      case Type::List:
      case Type::Tuple:
        return v;
      case Type::Dict: {
        std::vector<Value> keys;
        for (const auto& item : v.dict->items) keys.push_back(item.first);
        return NewList(std::move(keys));
      }
      case Type::String: {
        std::vector<Value> items;
        for (const Char& c : Chars(v.Bytes())) items.push_back(Of(v.text->Sub(c.pos, c.length)));
        return NewList(std::move(items));
      }
      default:
        throw Error(std::string("cannot go through ") + TypeName(v.type));
    }
  }

  int64_t Length(const Value& v) {
    switch (v.type) {
      case Type::Undefined:
        return 0;
      case Type::String:
        Step(v.Bytes().size() / 64u);
        return static_cast<int64_t>(CountChars(v.Bytes()));
      case Type::List:
      case Type::Tuple:
        return static_cast<int64_t>(v.list->items.size());
      case Type::Dict:
        return static_cast<int64_t>(v.dict->items.size());
      default:
        throw Error(std::string(TypeName(v.type)) + " has no length");
    }
  }

  Value Bind(const Value& self, const std::string& name) {
    Callable* c = New(callables_);
    c->name = name;
    c->self = self;
    return Of(c);
  }

  // value.name
  Value Attribute(const Value& v, const std::string& name) {
    switch (v.type) {
      case Type::Undefined:
        throw Error("cannot read " + name + " of an undefined value");
      case Type::Namespace:
        if (const Value* found = v.dict->FindName(name)) return *found;
        return {};
      case Type::Dict:
        // As in Jinja2, x.items is the method even if there is such a key; x['items'] is the key.
        if (IsMethod(v.type, name)) return Bind(v, name);
        if (const Value* found = v.dict->FindName(name)) return *found;
        return {};
      case Type::Loop:
        return LoopAttribute(v, name);
      case Type::String:
      case Type::List:
      case Type::Tuple:
        if (IsMethod(v.type, name)) return Bind(v, name);
        return {};
      default:
        return {};
    }
  }

  Value LoopAttribute(const Value& v, const std::string& name) {
    const Loop& loop = *v.loop;
    const int64_t at = static_cast<int64_t>(loop.at);
    const int64_t length = static_cast<int64_t>(loop.items->items.size());
    if (name == "index") return Value::Int(at + 1);
    if (name == "index0") return Value::Int(at);
    if (name == "revindex") return Value::Int(length - at);
    if (name == "revindex0") return Value::Int(length - at - 1);
    if (name == "first") return Value::Bool(at == 0);
    if (name == "last") return Value::Bool(at + 1 == length);
    if (name == "length") return Value::Int(length);
    if (name == "depth") return Value::Int(loop.depth);
    if (name == "depth0") return Value::Int(loop.depth - 1);
    if (name == "previtem") return at > 0 ? loop.items->items[loop.at - 1u] : Value{};
    if (name == "nextitem") return at + 1 < length ? loop.items->items[loop.at + 1u] : Value{};
    if (name == "cycle" || name == "changed") return Bind(v, name);
    return {};
  }

  // value[key]
  Value Item(const Value& v, const Value& key) {
    if (v.IsUndefined()) throw Error("cannot read an item of an undefined value");
    if (v.IsDict()) {
      if (!key.IsUndefined() && key.type != Type::List && key.type != Type::Dict) {
        if (const Value* found = v.dict->Find(KeyOf(key))) return *found;
      }
      return key.IsString() && v.type == Type::Dict && IsMethod(v.type, key.Bytes()) ? Bind(v, key.Bytes()) : Value{};
    }
    if (key.IsString()) return Attribute(v, key.Bytes());
    if (!key.IsInt()) return {};
    int64_t at = key.AsInt();
    if (v.IsString()) {
      const std::string& s = v.Bytes();
      Step(s.size() / 8u);
      const int64_t length = static_cast<int64_t>(CountChars(s));
      if (at < 0) at += length;
      if (at < 0 || at >= length) return {};
      if (length == static_cast<int64_t>(s.size())) return Of(v.text->Sub(static_cast<size_t>(at), 1));
      size_t pos = 0;
      for (uint32_t cp = 0;; --at) {
        size_t size = 0;
        DecodeUtf8(s, pos, cp, size);
        if (at == 0) return Of(v.text->Sub(pos, size));
        pos += size;
      }
    }
    if (v.IsList()) {
      const int64_t length = static_cast<int64_t>(v.list->items.size());
      if (at < 0) at += length;
      if (at >= 0 && at < length) return v.list->items[static_cast<size_t>(at)];
    }
    return {};
  }

  Value SliceOf(const Value& v, const Value& start, const Value& stop, const Value& step) {
    const Text* text = v.IsList() ? nullptr : AsText(v);
    if (v.IsUndefined()) throw Error("cannot cut an undefined value");
    if (!v.IsList() && text == nullptr) throw Error(std::string("cannot cut ") + TypeName(v.type));
    const auto number = [&](const Value& part, int64_t missing) {
      return part.type == Type::None || part.IsUndefined() ? missing : NeedInt(part, "a slice");
    };
    const int64_t by = number(step, 1);
    if (by == 0) throw Error("a slice cannot have a step of 0");
    std::vector<Char> chars;
    if (text != nullptr) {
      Step(text->Bytes().size() / 2u);
      chars = Chars(text->Bytes());
    }
    const int64_t length = static_cast<int64_t>(text != nullptr ? chars.size() : v.list->items.size());
    const auto clamp = [&](int64_t at) {
      if (at < 0) at = at < -length ? -1 : at + length;
      return by > 0 ? std::clamp<int64_t>(at, 0, length) : std::clamp<int64_t>(at, -1, length - 1);
    };
    const int64_t from = start.type == Type::None || start.IsUndefined() ? (by > 0 ? 0 : length - 1)
                                                                         : clamp(number(start, 0));
    const int64_t to = stop.type == Type::None || stop.IsUndefined() ? (by > 0 ? length : -1) : clamp(number(stop, 0));
    if (text != nullptr && by == 1) {
      if (from >= to) return Of(Text());
      const size_t begin = chars[static_cast<size_t>(from)].pos;
      const Char& last = chars[static_cast<size_t>(to - 1)];
      return Of(text->Sub(begin, last.pos + last.length - begin));
    }
    std::vector<Value> items;
    Text out;
    for (int64_t i = from; by > 0 ? i < to : i > to;) {
      Step();
      if (text != nullptr) {
        out.Append(*text, chars[static_cast<size_t>(i)].pos, chars[static_cast<size_t>(i)].length);
      } else {
        items.push_back(v.list->items[static_cast<size_t>(i)]);
      }
      if (by > length || by < -length) break;
      i += by;
    }
    return text != nullptr ? Of(std::move(out)) : NewList(std::move(items), v.type == Type::Tuple);
  }

  // ----- Statements -----

  // Collects what fn writes.
  template <typename Fn>
  Value Capture(Fn&& fn) {
    Text text;
    {
      // Not with catch and throw: macros can nest deeply, and MSVC frees the stack of a caught exception only after the
      // last handler.
      struct Restore {
        Text*& out;
        Text* const before;
        ~Restore() { out = before; }
      } const restore{out_, out_};
      out_ = &text;
      fn();
    }
    return Of(std::move(text));
  }

  // Runs fn with a new scope. A scope that a macro may need later is kept.
  template <typename Fn>
  void InScope(Scope& parent, Fn&& fn) {
    auto scope = std::make_unique<Scope>();
    scope->parent = &parent;
    fn(*scope);
    if (!scope->captured) return;
    Charge(sizeof(Scope));
    scopes_.push_back(std::move(scope));
  }

  Flow Exec(const Node& n, Scope& scope) {
    const Depth depth(*this);
    Step();
    line_ = n.line;
    switch (n.kind) {
      case Kind::Body:
        for (const NodePtr& child : n.kids) {
          const Flow flow = Exec(*child, scope);
          if (flow != Flow::Normal) return flow;
        }
        break;
      case Kind::Data:
        AppendText(*out_, n.value);
        break;
      case Kind::Output:
        AppendText(*out_, Eval(*n.kids[0], scope));
        break;
      case Kind::If:
        for (size_t i = 0; i < n.kids.size(); ++i) {
          if (IsTrue(Eval(*n.kids[i], scope))) return Exec(*n.body[i], scope);
        }
        if (n.flag) return Exec(*n.body.back(), scope);
        break;
      case Kind::For:
        ExecFor(n, scope);
        break;
      case Kind::Break:
        return Flow::Break;
      case Kind::Continue:
        return Flow::Continue;
      case Kind::With: {
        Flow flow = Flow::Normal;
        InScope(scope, [&](Scope& inner) {
          for (size_t i = 0; i < n.names.size(); ++i) inner.variables[n.names[i]] = Eval(*n.kids[i], scope);
          flow = Exec(*n.body[0], inner);
        });
        return flow;
      }
      default:
        ExecOther(n, scope);
        break;
    }
    return Flow::Normal;
  }

  LITENPU_NOINLINE void ExecOther(const Node& n, Scope& scope) {
    switch (n.kind) {
      case Kind::Set:
        Assign(*n.kids[0], Eval(*n.kids[1], scope), scope);
        break;
      case Kind::SetBlock:
        Assign(*n.kids[0], FilterBody(n, scope), scope);
        break;
      case Kind::FilterBlock:
        AppendText(*out_, FilterBody(n, scope));
        break;
      case Kind::Macro:
        scope.variables[n.name] = MakeMacro(n, scope);
        break;
      case Kind::CallBlock: {
        const Value caller = MakeMacro(n, scope);
        AppendText(*out_, EvalCall(*n.args[0], scope, &caller));
        break;
      }
      case Kind::Do:
        (void)Eval(*n.kids[0], scope);
        break;
      default:
        break;
    }
  }

  Value FilterBody(const Node& n, Scope& scope) {
    Value v = Capture([&] { InScope(scope, [&](Scope& inner) { (void)Exec(*n.body[0], inner); }); });
    for (const NodePtr& filter : n.args) v = Filter(filter->name, v, EvalArgs(*filter, scope));
    return v;
  }

  Value MakeMacro(const Node& n, Scope& scope) {
    for (Scope* s = &scope; s != nullptr && !s->captured; s = s->parent) s->captured = true;
    Callable* c = New(callables_);
    c->macro = &n;
    c->scope = &scope;
    c->name = n.name;
    return Of(c);
  }

  void Assign(const Node& target, const Value& value, Scope& scope) {
    if (target.kind == Kind::Name) {
      scope.variables[target.name] = value;
    } else if (target.kind == Kind::Attribute) {
      const Value object = Eval(*target.kids[0], scope);
      if (object.type != Type::Namespace) throw Error("only a namespace can have its attributes set");
      Put(object.dict, Of(target.name), value);
    } else {
      const Value items = ToList(value);
      if (items.list->items.size() != target.kids.size()) {
        throw Error("cannot unpack " + std::to_string(items.list->items.size()) + " values into " +
                    std::to_string(target.kids.size()) + " names");
      }
      for (size_t i = 0; i < target.kids.size(); ++i) Assign(*target.kids[i], items.list->items[i], scope);
    }
  }

  LITENPU_NOINLINE void ExecFor(const Node& n, Scope& scope) {
    Value items = ToList(Eval(*n.kids[1], scope));
    if (n.kids.size() == 3u) {
      std::vector<Value> kept;
      for (size_t i = 0; i < items.list->items.size(); ++i) {
        InScope(scope, [&](Scope& inner) {
          Assign(*n.kids[0], items.list->items[i], inner);
          if (IsTrue(Eval(*n.kids[2], inner))) kept.push_back(items.list->items[i]);
        });
      }
      items = NewList(std::move(kept));
    }
    if (items.list->items.empty()) {
      if (!n.other.empty()) (void)Exec(*n.other[0], scope);
      return;
    }
    Value loop;
    loop.type = Type::Loop;
    loop.loop = New(loops_);
    loop.loop->items = items.list;
    loop.loop->depth = ++loop_depth_;
    Flow flow = Flow::Normal;
    for (size_t i = 0; i < items.list->items.size() && flow != Flow::Break; ++i) {
      InScope(scope, [&](Scope& inner) {
        loop.loop->at = i;
        inner.variables["loop"] = loop;
        Assign(*n.kids[0], items.list->items[i], inner);
        flow = Exec(*n.body[0], inner);
      });
    }
    --loop_depth_;
  }

  // ----- Expressions -----

  Value Eval(const Node& n, Scope& scope) {
    const Depth depth(*this);
    Step();
    line_ = n.line;
    switch (n.kind) {
      case Kind::Constant:
        return n.value;
      case Kind::Name:
        for (const Scope* s = &scope; s != nullptr; s = s->parent) {
          const auto it = s->variables.find(n.name);
          if (it != s->variables.end()) return it->second;
        }
        return {};
      case Kind::Attribute:
        return EvalAttribute(n, scope);
      case Kind::Not:
        return Value::Bool(!IsTrue(Eval(*n.kids[0], scope)));
      case Kind::And:
      case Kind::Or: {
        Value left = Eval(*n.kids[0], scope);
        return IsTrue(left) == (n.kind == Kind::Or) ? left : Eval(*n.kids[1], scope);
      }
      case Kind::Condition:
        if (IsTrue(Eval(*n.kids[0], scope))) return Eval(*n.kids[1], scope);
        return n.kids.size() == 3u ? Eval(*n.kids[2], scope) : Value{};
      case Kind::Call:
        return EvalCall(n, scope, nullptr);
      default:
        return EvalOther(n, scope);
    }
  }

  LITENPU_NOINLINE Value EvalAttribute(const Node& n, Scope& scope) {
    const Value object = Eval(*n.kids[0], scope);
    if (object.IsUndefined()) {
      const Node& of = *n.kids[0];
      throw Error((of.kind == Kind::Name || of.kind == Kind::Attribute ? of.name : "a value") +
                  " is undefined, so it has no " + n.name);
    }
    return Attribute(object, n.name);
  }

  LITENPU_NOINLINE Value EvalOther(const Node& n, Scope& scope) {
    switch (n.kind) {
      case Kind::ListLiteral:
      case Kind::TupleLiteral: {
        std::vector<Value> items;
        for (const NodePtr& kid : n.kids) items.push_back(Eval(*kid, scope));
        return NewList(std::move(items), n.kind == Kind::TupleLiteral);
      }
      case Kind::DictLiteral: {
        Dict* dict = NewDict();
        for (size_t i = 0; i < n.kids.size(); i += 2u) {
          const Value key = Eval(*n.kids[i], scope);
          Put(dict, key, Eval(*n.kids[i + 1u], scope));
        }
        return Of(dict);
      }
      case Kind::Subscript: {
        const Value object = Eval(*n.kids[0], scope);
        return Item(object, Eval(*n.kids[1], scope));
      }
      case Kind::Slice: {
        const Value object = Eval(*n.kids[0], scope);
        const Value start = Eval(*n.kids[1], scope);
        const Value stop = Eval(*n.kids[2], scope);
        return SliceOf(object, start, stop, Eval(*n.kids[3], scope));
      }
      case Kind::Filter: {
        const Value v = Eval(*n.kids[0], scope);
        const Args args = EvalArgs(n, scope);
        line_ = n.line;
        return Filter(n.name, v, args);
      }
      case Kind::Test: {
        const Value v = Eval(*n.kids[0], scope);
        return Value::Bool(Test(n.name, v, EvalArgs(n, scope)) != n.flag);
      }
      case Kind::Concat: {
        Text out;
        for (const NodePtr& kid : n.kids) AppendText(out, Eval(*kid, scope));
        return Of(std::move(out));
      }
      case Kind::Compare: {
        Value left = Eval(*n.kids[0], scope);
        for (size_t i = 0; i < n.names.size(); ++i) {
          Value right = Eval(*n.kids[i + 1u], scope);
          if (!Compare(n.names[i], left, right)) return Value::Bool(false);
          left = std::move(right);
        }
        return Value::Bool(true);
      }
      case Kind::Negate:
      case Kind::Plus: {
        const Value v = Eval(*n.kids[0], scope);
        if (!v.IsNumber()) throw Error(std::string("cannot negate ") + TypeName(v.type));
        if (n.kind == Kind::Plus) return v.IsInt() ? Value::Int(v.AsInt()) : v;
        return v.IsInt() ? Arithmetic(Kind::Subtract, Value::Int(0), v) : Value::Float(-v.number);
      }
      default: {
        const Value left = Eval(*n.kids[0], scope);
        return Arithmetic(n.kind, left, Eval(*n.kids[1], scope));
      }
    }
  }

  bool Compare(const std::string& op, const Value& a, const Value& b) {
    if (op == "==") return Equal(a, b);
    if (op == "!=") return !Equal(a, b);
    if (op == "in") return Contains(b, a);
    if (op == "not in") return !Contains(b, a);
    if (op == "<") return Less(a, b);
    if (op == ">") return Less(b, a);
    return op == "<=" ? !Less(b, a) : !Less(a, b);
  }

  Value Arithmetic(Kind op, const Value& a, const Value& b) {
    if (op == Kind::Add) {
      const Text* x = AsText(a);
      const Text* y = AsText(b);
      if (x != nullptr && y != nullptr && (a.IsString() || b.IsString())) {
        CheckText(uint64_t{x->Bytes().size()} + y->Bytes().size());
        Text out = *x;
        out.Append(*y);
        return Of(std::move(out));
      }
      if (a.IsList() && a.type == b.type) {
        std::vector<Value> items = a.list->items;
        items.insert(items.end(), b.list->items.begin(), b.list->items.end());
        return NewList(std::move(items), a.type == Type::Tuple);
      }
    }
    if (op == Kind::Modulo && a.IsString()) {
      return Of(PercentFormat(*a.text, b.type == Type::Tuple ? b.list->items : std::vector<Value>{b}));
    }
    if (op == Kind::Multiply && (a.IsInt() || b.IsInt()) && (a.IsString() || a.IsList() || b.IsString() || b.IsList())) {
      return Repeat(a.IsInt() ? b : a, (a.IsInt() ? a : b).AsInt());
    }
    if (!a.IsNumber() || !b.IsNumber()) {
      throw Error(std::string("cannot calculate with ") + TypeName(a.type) + " and " + TypeName(b.type));
    }
    if (a.IsInt() && b.IsInt() && op != Kind::Divide) return IntArithmetic(op, a.AsInt(), b.AsInt());
    const double x = a.AsDouble();
    const double y = b.AsDouble();
    switch (op) {
      case Kind::Add:
        return Value::Float(x + y);
      case Kind::Subtract:
        return Value::Float(x - y);
      case Kind::Multiply:
        return Value::Float(x * y);
      case Kind::Power:
        return Value::Float(std::pow(x, y));
      default:
        break;
    }
    if (y == 0.0) throw Error("division by zero");
    if (op == Kind::Divide) return Value::Float(x / y);
    if (op == Kind::FloorDivide) return Value::Float(std::floor(x / y));
    const double rest = std::fmod(x, y);
    return Value::Float(rest != 0.0 && (rest < 0) != (y < 0) ? rest + y : rest);
  }

  static int64_t CheckedMultiply(int64_t a, int64_t b) {
    if (a != 0 && b != 0) {
      const bool same = (a < 0) == (b < 0);
      const int64_t limit = same ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
      // Divides the limit by the positive or by the only negative factor, which cannot overflow.
      const bool overflow = same ? (a > 0 ? a > limit / b : a < limit / b) : (a > 0 ? b < limit / a : a < limit / b);
      if (overflow) throw Error("a number is too large");
    }
    return a * b;
  }

  static Value IntArithmetic(Kind op, int64_t a, int64_t b) {
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
    switch (op) {
      case Kind::Add:
        if (b > 0 ? a > kMax - b : a < kMin - b) throw Error("a number is too large");
        return Value::Int(a + b);
      case Kind::Subtract:
        if (b < 0 ? a > kMax + b : a < kMin + b) throw Error("a number is too large");
        return Value::Int(a - b);
      case Kind::Multiply:
        return Value::Int(CheckedMultiply(a, b));
      case Kind::Power: {
        if (b < 0) return Value::Float(std::pow(static_cast<double>(a), static_cast<double>(b)));
        int64_t result = 1;
        if (a == 0 || a == 1) return Value::Int(b == 0 ? 1 : a);
        if (a == -1) return Value::Int(b % 2 == 0 ? 1 : -1);
        for (int64_t i = 0; i < b; ++i) result = CheckedMultiply(result, a);
        return Value::Int(result);
      }
      default:
        break;
    }
    if (b == 0) throw Error("division by zero");
    if (b == -1) return op == Kind::Modulo ? Value::Int(0) : IntArithmetic(Kind::Subtract, 0, a);
    // Python rounds down, and the rest has the sign of b.
    const bool adjust = a % b != 0 && (a < 0) != (b < 0);
    return Value::Int(op == Kind::Modulo ? a % b + (adjust ? b : 0) : a / b - (adjust ? 1 : 0));
  }

  Value Repeat(const Value& v, int64_t times) {
    const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(times, 0));
    if (v.IsString()) {
      const size_t size = v.Bytes().size();
      if (size > 0) CheckText(n > kMaxText ? n : n * size);
      Text out;
      for (uint64_t i = 0; i < n && size > 0; ++i) out.Append(*v.text);
      return Of(std::move(out));
    }
    const size_t size = v.list->items.size();
    if (size > 0) CheckText(n > kMaxText ? n : n * size * sizeof(Value));
    std::vector<Value> items;
    for (uint64_t i = 0; i < n && size > 0; ++i) items.insert(items.end(), v.list->items.begin(), v.list->items.end());
    return NewList(std::move(items), v.type == Type::Tuple);
  }

  // ----- Calls -----

  Args EvalArgs(const Node& n, Scope& scope) {
    Args args;
    for (const NodePtr& arg : n.args) {
      Value v = Eval(*arg->kids[0], scope);
      if (arg->flag) {
        const Value items = ToList(v);
        args.positional.insert(args.positional.end(), items.list->items.begin(), items.list->items.end());
      } else if (!arg->name.empty()) {
        args.named.emplace_back(arg->name, std::move(v));
      } else {
        args.positional.push_back(std::move(v));
      }
    }
    return args;
  }

  LITENPU_NOINLINE Value EvalCall(const Node& n, Scope& scope, const Value* caller) {
    const Node& target = *n.kids[0];
    // Methods are called without making a value for the bound method first.
    if (target.kind == Kind::Attribute) {
      const Value self = Eval(*target.kids[0], scope);
      if (IsMethod(self.type, target.name)) {
        const Args args = EvalArgs(n, scope);
        line_ = n.line;
        return Method(self, target.name, args);
      }
      if (self.IsUndefined()) return EvalAttribute(target, scope);  // throws
      return Call(Attribute(self, target.name), target.name, EvalArgs(n, scope), caller);
    }
    const Value callee = Eval(target, scope);
    return Call(callee, target.kind == Kind::Name ? target.name : "a value", EvalArgs(n, scope), caller);
  }

  Value Call(const Value& callee, const std::string& name, const Args& args, const Value* caller) {
    if (callee.type != Type::Callable) {
      throw Error(name + " is " + TypeName(callee.type) + ", which cannot be called");
    }
    const Callable& c = *callee.callable;
    if (c.macro != nullptr) return CallMacro(c, args, caller);
    if (!c.self.IsUndefined()) return Method(c.self, c.name, args);
    return CallGlobal(c.name, args);
  }

  LITENPU_NOINLINE Value CallMacro(const Callable& c, const Args& args, const Value* caller) {
    const Node& macro = *c.macro;
    return Capture([&] {
      InScope(*c.scope, [&](Scope& scope) {
        const size_t count = macro.names.size();
        if (args.positional.size() > count && !macro.flag) throw Error(c.name + " gets too many arguments");
        for (const auto& [key, value] : args.named) {
          if (std::find(macro.names.begin(), macro.names.end(), key) != macro.names.end()) continue;
          if (key != "caller" && !macro.flag) throw Error(c.name + " has no parameter " + key);
        }
        const size_t first_default = count - macro.kids.size();
        for (size_t i = 0; i < count; ++i) {
          const Value* given = args.Get(i, macro.names[i]);
          scope.variables[macro.names[i]] =
              given != nullptr ? *given : i >= first_default ? Eval(*macro.kids[i - first_default], scope) : Value{};
        }
        if (macro.flag) {
          std::vector<Value> rest;
          for (size_t i = count; i < args.positional.size(); ++i) rest.push_back(args.positional[i]);
          scope.variables["varargs"] = NewList(std::move(rest), true);
          Dict* named = NewDict();
          for (const auto& [key, value] : args.named) {
            if (std::find(macro.names.begin(), macro.names.end(), key) == macro.names.end()) Put(named, Of(key), value);
          }
          scope.variables["kwargs"] = Of(named);
        }
        if (caller != nullptr) {
          scope.variables["caller"] = *caller;
        } else if (const Value* given = args.Get(args.positional.size(), "caller")) {
          scope.variables["caller"] = *given;
        }
        (void)Exec(*macro.body[0], scope);
      });
    });
  }

  LITENPU_NOINLINE Value CallGlobal(const std::string& name, const Args& args) {
    const Value* first = args.Get(0, name == "raise_exception" ? "message" : "format");
    if (name == "raise_exception") throw Error(first != nullptr ? ToText(*first).Bytes() : "the template failed");
    if (name == "strftime_now") {
      if (first == nullptr) throw Error("strftime_now needs a format");
      return Of(FormatTime(now_, NeedText(*first, "strftime_now").Bytes()));
    }
    if (name == "range") {
      int64_t start = 0;
      int64_t stop = 0;
      int64_t step = 1;
      const size_t n = args.positional.size();
      if (n < 1 || n > 3) throw Error("range needs 1 to 3 arguments");
      if (n > 1) start = NeedInt(args.positional[0], "range");
      stop = NeedInt(args.positional[n > 1 ? 1u : 0u], "range");
      if (n > 2) step = NeedInt(args.positional[2], "range");
      if (step == 0) throw Error("range cannot have a step of 0");
      std::vector<Value> items;
      const uint64_t distance = step > 0 ? (stop > start ? static_cast<uint64_t>(stop) - static_cast<uint64_t>(start) : 0u)
                                         : (start > stop ? static_cast<uint64_t>(start) - static_cast<uint64_t>(stop) : 0u);
      const uint64_t by = step > 0 ? static_cast<uint64_t>(step) : uint64_t{0} - static_cast<uint64_t>(step);
      const uint64_t count = distance / by + (distance % by != 0 ? 1u : 0u);
      if (count > 1000000u) throw Error("range is too long");
      for (uint64_t i = 0; i < count; ++i) items.push_back(Value::Int(start + static_cast<int64_t>(i) * step));
      return NewList(std::move(items));
    }
    // namespace and dict
    Dict* dict = NewDict();
    for (const Value& from : args.positional) {
      if (from.IsDict()) {
        for (const auto& [key, value] : from.dict->items) Put(dict, key, value);
        continue;
      }
      const Value pairs = ToList(from);
      for (const Value& pair : pairs.list->items) {
        if (!pair.IsList() || pair.list->items.size() != 2u) throw Error(name + " needs pairs");
        Put(dict, pair.list->items[0], pair.list->items[1]);
      }
    }
    for (const auto& [key, value] : args.named) Put(dict, Of(key), value);
    Value v = Of(dict);
    if (name == "namespace") v.type = Type::Namespace;
    return v;
  }

  // ----- Text formats -----

  static int64_t ReadNumber(std::string_view s, size_t& at) {
    int64_t n = 0;
    for (; at < s.size() && IsDigit(s[at]); ++at) n = std::min<int64_t>(n * 10 + (s[at] - '0'), 1000000);
    return n;
  }

  void AppendFormatted(Text& out, const Value& v, FormatSpec spec) {
    Text body;
    std::string sign;
    const bool number = v.IsNumber() && spec.type != 's' && spec.type != 'r' && (v.type != Type::Bool || spec.type != '\0');
    if (!number) {
      if (spec.type != '\0' && spec.type != 's' && spec.type != 'r') {
        throw Error(std::string("cannot format ") + TypeName(v.type) + " as a number");
      }
      if (spec.type == 'r') {
        AppendRepr(body, v);
      } else {
        AppendText(body, v);
      }
      if (spec.precision >= 0) {
        const std::vector<Char> chars = Chars(body.Bytes());
        if (chars.size() > static_cast<size_t>(spec.precision)) {
          body = body.Sub(0, chars[static_cast<size_t>(spec.precision)].pos);
        }
      }
    } else {
      std::string digits;
      if (spec.type == 'f' || spec.type == 'F') {
        digits = Fixed(v.AsDouble(), spec.precision < 0 ? 6 : static_cast<int>(std::min<int64_t>(spec.precision, 100)));
      } else if (v.IsInt() || spec.type == 'd' || spec.type == 'i' || spec.type == 'x' || spec.type == 'X') {
        if (!v.IsInt() && !Fits(v.number)) throw Error("a number is too large");
        const int64_t i = v.IsInt() ? v.AsInt() : static_cast<int64_t>(v.number);
        if (spec.type == 'x' || spec.type == 'X') {
          uint64_t rest = i < 0 ? uint64_t{0} - static_cast<uint64_t>(i) : static_cast<uint64_t>(i);
          do digits.insert(digits.begin(), (spec.type == 'x' ? "0123456789abcdef" : "0123456789ABCDEF")[rest & 15u]);
          while ((rest >>= 4) != 0);
          if (i < 0) digits.insert(digits.begin(), '-');
        } else {
          digits = std::to_string(i);
        }
      } else if (spec.type == '\0' && spec.precision < 0) {
        digits = DoubleToString(v.number);
      } else {
        throw Error(std::string("unsupported number format ") + spec.type);
      }
      if (digits[0] == '-') {
        sign = "-";
        digits.erase(0, 1);
      } else if (spec.plus) {
        sign = "+";
      }
      if (spec.comma) {
        size_t whole = std::min(digits.find('.'), digits.size());
        while (whole > 3u) digits.insert(whole -= 3u, ",");
      }
      body.Append(digits, true);
    }
    const int64_t length = static_cast<int64_t>(CountChars(body.Bytes()) + sign.size());
    const int64_t missing = std::max<int64_t>(spec.width - length, 0);
    CheckText(out.Bytes().size() + static_cast<uint64_t>(missing) * spec.fill.size());
    const char align = spec.align != '\0' ? spec.align : number ? '>' : '<';
    const int64_t before = align == '<' ? 0 : align == '^' ? missing / 2 : missing;
    if (align == '=') out.Append(sign, true);
    for (int64_t i = 0; i < before; ++i) out.Append(spec.fill, true);
    if (align != '=') out.Append(sign, true);
    out.Append(body);
    for (int64_t i = before; i < missing; ++i) out.Append(spec.fill, true);
  }

  static std::string Fixed(double d, int precision) {
    if (!std::isfinite(d)) return DoubleToString(d);
    char buffer[512];
    const int n = std::snprintf(buffer, sizeof(buffer), "%.*f", precision, d);
    std::string s(buffer, static_cast<size_t>(std::clamp(n, 0, 511)));
    // The locale decides what the decimal point looks like.
    for (char& c : s) {
      if (!IsDigit(c) && c != '-') c = '.';
    }
    return s;
  }

  // "%s has %d" % (a, b)
  Text PercentFormat(const Text& format, const std::vector<Value>& values) {
    const std::string& s = format.Bytes();
    Text out;
    size_t used = 0;
    for (size_t at = 0; at < s.size();) {
      const size_t next = std::min(s.find('%', at), s.size());
      out.Append(format, at, next - at);
      at = next;
      if (at == s.size()) break;
      ++at;
      if (at < s.size() && s[at] == '%') {
        out.Append(format, at++, 1);
        continue;
      }
      const Value* value = nullptr;
      if (at < s.size() && s[at] == '(') {
        const size_t close = s.find(')', at);
        if (close == std::string::npos || values.size() != 1u || !values[0].IsDict()) throw Error("bad % format");
        value = values[0].dict->FindName(s.substr(at + 1u, close - at - 1u));
        if (value == nullptr) throw Error("a value for the % format is missing");
        at = close + 1u;
        used = 1;
      }
      FormatSpec spec;
      spec.align = '>';
      for (; at < s.size() && std::string_view("-0+").find(s[at]) != std::string_view::npos; ++at) {
        if (s[at] == '-') spec.align = '<';
        if (s[at] == '+') spec.plus = true;
        if (s[at] == '0' && spec.align != '<') {
          spec.align = '=';
          spec.fill = "0";
        }
      }
      spec.width = ReadNumber(s, at);
      if (at < s.size() && s[at] == '.') {
        ++at;
        spec.precision = ReadNumber(s, at);
      }
      if (at == s.size() || std::string_view("srdixXfF").find(s[at]) == std::string_view::npos) throw Error("bad % format");
      spec.type = s[at++];
      if (spec.align == '=' && (spec.type == 's' || spec.type == 'r')) {
        spec.align = '>';
        spec.fill = " ";
      }
      if (value == nullptr) {
        if (used == values.size()) throw Error("the % format needs more values");
        value = &values[used++];
      }
      AppendFormatted(out, *value, spec);
    }
    if (used < values.size() && !(values.size() == 1u && values[0].IsDict())) throw Error("the % format needs fewer values");
    return out;
  }

  // "{} has {n:02d}".format(a, n=b)
  Text BraceFormat(const Text& format, const Args& args) {
    const std::string& s = format.Bytes();
    Text out;
    size_t next_index = 0;
    for (size_t at = 0; at < s.size(); ++at) {
      if (s[at] != '{' && s[at] != '}') {
        const size_t end = std::min(s.find_first_of("{}", at), s.size());
        out.Append(format, at, end - at);
        at = end - 1u;
        continue;
      }
      if (at + 1u < s.size() && s[at + 1u] == s[at]) {
        out.Append(format, at++, 1);
        continue;
      }
      const size_t end = s.find('}', at);
      if (s[at] == '}' || end == std::string::npos) throw Error("bad format string");
      const std::string field = s.substr(at + 1u, end - at - 1u);
      at = end;
      size_t name_end = std::min(field.find_first_of(":!.["), field.size());
      const std::string name = field.substr(0, name_end);
      size_t index = std::string::npos;
      if (name.empty()) {
        index = next_index++;
      } else if (IsDigit(name[0])) {
        size_t p = 0;
        index = static_cast<size_t>(ReadNumber(name, p));
      }
      const Value* value = nullptr;
      if (index != std::string::npos) {
        if (index < args.positional.size()) value = &args.positional[index];
      } else {
        for (const auto& [key, v] : args.named) {
          if (key == name) value = &v;
        }
      }
      if (value == nullptr) throw Error("a value for the format string is missing");
      FormatSpec spec;
      if (field.compare(name_end, 2, "!r") == 0 || field.compare(name_end, 2, "!s") == 0) {
        spec.type = field[name_end + 1u];
        name_end += 2u;
      }
      if (name_end < field.size()) {
        if (field[name_end] != ':') throw Error("unsupported format string");
        ReadSpec(field.substr(name_end + 1u), spec);
        if (!value->IsNumber() && !value->IsString() && spec.type == '\0' && name_end + 1u < field.size()) {
          throw Error(std::string("cannot format ") + TypeName(value->type) + " like this");
        }
      }
      AppendFormatted(out, *value, spec);
    }
    return out;
  }

  static void ReadSpec(const std::string& s, FormatSpec& spec) {
    size_t at = 0;
    const std::vector<Char> chars = Chars(s);
    const auto is_align = [](char c) { return c == '<' || c == '>' || c == '^' || c == '='; };
    if (chars.size() > 1u && is_align(s[chars[1].pos])) {
      spec.fill = s.substr(0, chars[0].length);
      spec.align = s[chars[1].pos];
      at = chars[1].pos + 1u;
    } else if (!s.empty() && is_align(s[0])) {
      spec.align = s[at++];
    }
    if (at < s.size() && (s[at] == '+' || s[at] == '-')) spec.plus = s[at++] == '+';
    if (at < s.size() && s[at] == '0' && spec.align == '\0') {
      spec.align = '=';
      spec.fill = "0";
      ++at;
    }
    spec.width = ReadNumber(s, at);
    if (at < s.size() && s[at] == ',') {
      spec.comma = true;
      ++at;
    }
    if (at < s.size() && s[at] == '.') {
      ++at;
      spec.precision = ReadNumber(s, at);
    }
    if (at < s.size()) spec.type = s[at++];
    if (at != s.size()) throw Error("unsupported format string");
  }

  // ----- Methods -----

  static bool IsMethod(Type type, std::string_view name) {
    static const std::vector<std::string_view> kString = {
        "upper", "lower", "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "startswith", "endswith",
        "replace", "find", "rfind", "index", "count", "join", "title", "capitalize", "isdigit", "isdecimal", "isnumeric",
        "isalpha", "isalnum", "isspace", "isupper", "islower", "format", "removeprefix", "removesuffix", "zfill",
        "partition", "rpartition", "ljust", "rjust", "center"};
    static const std::vector<std::string_view> kList = {"append", "pop", "extend", "insert", "index", "count", "copy", "reverse"};
    static const std::vector<std::string_view> kDict = {"get", "keys", "values", "items", "pop", "update", "setdefault", "copy"};
    const auto has = [&](const std::vector<std::string_view>& names) {
      return std::find(names.begin(), names.end(), name) != names.end();
    };
    switch (type) {
      case Type::String: return has(kString);
      case Type::List: return has(kList);
      case Type::Tuple: return name == "index" || name == "count";
      case Type::Dict: return has(kDict);
      case Type::Loop: return name == "cycle" || name == "changed";
      default: return false;
    }
  }

  LITENPU_NOINLINE Value Method(const Value& self, const std::string& name, const Args& args) {
    if (self.IsList()) return ListMethod(self, name, args);
    if (self.type == Type::Dict) return DictMethod(self, name, args);
    if (self.type == Type::Loop) return LoopMethod(self, name, args);
    return StringMethod(*self.text, name, args);
  }

  static const Value& NeedArg(const Args& args, size_t index, std::string_view name, const std::string& of) {
    const Value* v = args.Get(index, name);
    if (v == nullptr) throw Error(of + " needs more arguments");
    return *v;
  }

  static size_t IndexIn(int64_t at, size_t size, bool allow_end) {
    if (at < 0) at += static_cast<int64_t>(size);
    if (at < 0 || at > static_cast<int64_t>(size) || (!allow_end && at == static_cast<int64_t>(size))) {
      throw Error("an index is out of range");
    }
    return static_cast<size_t>(at);
  }

  Value ListMethod(const Value& self, const std::string& name, const Args& args) {
    std::vector<Value>& items = self.list->items;
    if (name == "append") {
      Charge(sizeof(Value));
      items.push_back(NeedArg(args, 0, "", name));
      return Value::None();
    }
    if (name == "extend") {
      const std::vector<Value> more = ToList(NeedArg(args, 0, "", name)).list->items;
      Charge(more.size() * sizeof(Value));
      items.insert(items.end(), more.begin(), more.end());
      return Value::None();
    }
    if (name == "insert") {
      const int64_t at = NeedInt(NeedArg(args, 0, "", name), "insert");
      const int64_t size = static_cast<int64_t>(items.size());
      Charge(sizeof(Value));
      Step(items.size() / 8u);
      items.insert(items.begin() + static_cast<std::ptrdiff_t>(std::clamp<int64_t>(at < 0 ? at + size : at, 0, size)),
                   NeedArg(args, 1, "", name));
      return Value::None();
    }
    if (name == "pop") {
      const size_t at = IndexIn(args.positional.empty() ? -1 : NeedInt(args.positional[0], "pop"), items.size(), false);
      Step((items.size() - at) / 8u);
      Value v = items[at];
      items.erase(items.begin() + static_cast<std::ptrdiff_t>(at));
      return v;
    }
    if (name == "copy") return NewList(items);
    if (name == "reverse") {
      Step(items.size());
      std::reverse(items.begin(), items.end());
      return Value::None();
    }
    const Value& wanted = NeedArg(args, 0, "", name);
    int64_t count = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      if (!Equal(items[i], wanted)) continue;
      if (name == "index") return Value::Int(static_cast<int64_t>(i));
      ++count;
    }
    if (name == "index") throw Error("index does not find the value");
    return Value::Int(count);
  }

  Value DictMethod(const Value& self, const std::string& name, const Args& args) {
    Dict& dict = *self.dict;
    if (name == "keys") return ToList(self);
    if (name == "items" || name == "values") {
      std::vector<Value> items;
      for (const auto& [key, value] : dict.items) items.push_back(name == "values" ? value : NewList({key, value}, true));
      return NewList(std::move(items));
    }
    if (name == "copy") {
      Dict* copy = NewDict();
      for (const auto& [key, value] : dict.items) Put(copy, key, value);
      return Of(copy);
    }
    if (name == "update") {
      for (const Value& from : args.positional) {
        if (!from.IsDict()) throw Error("update needs a dict");
        const auto items = from.dict->items;
        for (const auto& [key, value] : items) Put(&dict, key, value);
      }
      for (const auto& [key, value] : args.named) Put(&dict, Of(key), value);
      return Value::None();
    }
    const Value& key = NeedArg(args, 0, "key", name);
    const Value* fallback = args.Get(1, "default");
    const std::string encoded = KeyOf(key);
    if (const Value* found = dict.Find(encoded)) {
      Value v = *found;
      if (name == "pop") {
        Step(dict.items.size());
        dict.Erase(encoded);
      }
      return v;
    }
    if (name == "pop" && fallback == nullptr) throw Error("pop does not find the key");
    const Value v = fallback != nullptr ? *fallback : Value::None();
    if (name == "setdefault") Put(&dict, key, v);
    return v;
  }

  Value LoopMethod(const Value& self, const std::string& name, const Args& args) {
    Loop& loop = *self.loop;
    if (name == "cycle") {
      if (args.positional.empty()) throw Error("cycle needs an argument");
      return args.positional[loop.at % args.positional.size()];
    }
    bool same = loop.changed_called && loop.last_changed.size() == args.positional.size();
    for (size_t i = 0; same && i < args.positional.size(); ++i) same = Equal(loop.last_changed[i], args.positional[i]);
    loop.changed_called = true;
    loop.last_changed = args.positional;
    return Value::Bool(!same);
  }

  // Python's strip with a set of characters, or with spaces if chars is null.
  static Text Strip(const Text& text, const Value* chars, bool left, bool right) {
    const std::string_view s = text.Bytes();
    std::vector<Char> set;
    const bool spaces = chars == nullptr || chars->type == Type::None || chars->IsUndefined();
    if (!spaces) set = Chars(NeedText(*chars, "strip").Bytes());
    const auto drops = [&](uint32_t cp) {
      if (spaces) return IsSpace(cp);
      return std::any_of(set.begin(), set.end(), [&](const Char& c) { return c.cp == cp; });
    };
    size_t begin = 0;
    size_t end = s.size();
    while (left && begin < end) {
      uint32_t cp = 0;
      size_t length = 0;
      DecodeUtf8(s, begin, cp, length);
      if (!drops(cp)) break;
      begin += length;
    }
    while (right && end > begin) {
      size_t at = end - 1u;
      while (at > begin && end - at < 4u && (static_cast<unsigned char>(s[at]) & 0xC0u) == 0x80u) --at;
      uint32_t cp = 0;
      size_t length = 0;
      DecodeUtf8(s, at, cp, length);
      if (at + length != end) {  // not valid UTF-8, so only its last byte is looked at
        at = end - 1u;
        cp = 0xFFFDu;
      }
      if (!drops(cp)) break;
      end = at;
    }
    return text.Sub(begin, end - begin);
  }

  Value Split(const Text& text, const Value* separator, int64_t limit, bool from_right) {
    const std::string& s = text.Bytes();
    std::vector<std::pair<size_t, size_t>> parts;  // begin and end, in the order they are found
    const auto more = [&] { return limit < 0 || static_cast<int64_t>(parts.size()) < limit; };
    Step(s.size() / 4u);
    if (separator == nullptr || separator->type == Type::None) {
      std::vector<Char> chars = Chars(s);
      if (from_right) std::reverse(chars.begin(), chars.end());
      size_t i = 0;
      for (;;) {
        while (i < chars.size() && IsSpace(chars[i].cp)) ++i;
        if (i == chars.size()) break;
        const size_t start = i;
        if (!more()) {
          // The rest is one part. Only the spaces at its far end are kept.
          parts.emplace_back(from_right ? 0u : chars[start].pos,
                             from_right ? chars[start].pos + chars[start].length : s.size());
          break;
        }
        while (i < chars.size() && !IsSpace(chars[i].cp)) ++i;
        const Char& a = chars[from_right ? i - 1u : start];
        const Char& b = chars[from_right ? start : i - 1u];
        parts.emplace_back(a.pos, b.pos + b.length);
      }
    } else {
      const std::string& by = NeedText(*separator, "split").Bytes();
      if (by.empty()) throw Error("split needs a separator that is not empty");
      size_t begin = 0;
      size_t end = s.size();
      while (more()) {
        const size_t at = from_right ? (end >= by.size() ? s.rfind(by, end - by.size()) : std::string::npos)
                                     : s.find(by, begin);
        if (at == std::string::npos) break;
        if (from_right) {
          parts.emplace_back(at + by.size(), end);
          end = at;
        } else {
          parts.emplace_back(begin, at);
          begin = at + by.size();
        }
      }
      parts.emplace_back(begin, end);
    }
    if (from_right) std::reverse(parts.begin(), parts.end());
    std::vector<Value> items;
    items.reserve(parts.size());
    for (const auto& [begin, end] : parts) items.push_back(Of(text.Sub(begin, end - begin)));
    return NewList(std::move(items));
  }

  Text Replace(const Text& text, const Text& from, const Text& to, int64_t limit) {
    const std::string& s = text.Bytes();
    const std::string& by = from.Bytes();
    Step(s.size() / 4u);
    Text out;
    size_t at = 0;
    const auto add = [&] {
      CheckText(uint64_t{out.Bytes().size()} + to.Bytes().size());
      out.Append(to);
    };
    if (by.empty()) {
      for (const Char& c : Chars(s)) {
        if (limit == 0) break;
        --limit;
        add();
        out.Append(text, c.pos, c.length);
        at = c.pos + c.length;
      }
      if (limit != 0 && at == s.size()) add();
    } else {
      for (size_t next; limit != 0 && (next = s.find(by, at)) != std::string::npos; --limit) {
        Step();
        out.Append(text, at, next - at);
        // Checking the size here each time would take quadratic time.
        if (out.Bytes().size() + to.Bytes().size() > kMaxText) CheckText(uint64_t{kMaxText} + 1u);
        out.Append(to);
        at = next + by.size();
      }
    }
    out.Append(text, at, s.size() - at);
    return out;
  }

  Text Join(const Value& items, const Text& separator) {
    const Value list = ToList(items);
    Text out;
    for (size_t i = 0; i < list.list->items.size(); ++i) {
      if (i > 0) out.Append(separator);
      const Value& item = list.list->items[i];
      if (out.Bytes().size() > kMaxText) CheckText(out.Bytes().size());
      Step();
      if (item.IsString()) {
        out.Append(*item.text);
      } else {
        out.Append(ToText(item));
      }
    }
    return out;
  }

  static bool IsCased(uint32_t cp, bool upper) {
    const unicode::CharClass c = ClassOf(cp);
    return c == (upper ? unicode::CharClass::Upper : unicode::CharClass::Lower);
  }

  // isdigit and the like: all characters match, and there is at least one.
  static bool AllChars(const std::string& s, const std::function<bool(uint32_t)>& matches) {
    const std::vector<Char> chars = Chars(s);
    return !chars.empty() && std::all_of(chars.begin(), chars.end(), [&](const Char& c) { return matches(c.cp); });
  }

  static bool HasCase(const std::string& s, bool upper) {
    bool any = false;
    for (const Char& c : Chars(s)) {
      if (IsCased(c.cp, !upper)) return false;
      any = any || IsCased(c.cp, upper);
    }
    return any;
  }

  static bool IsLetter(uint32_t cp) {
    const unicode::CharClass c = ClassOf(cp);
    return c == unicode::CharClass::Upper || c == unicode::CharClass::Lower || c == unicode::CharClass::Title ||
           c == unicode::CharClass::OtherLetter;
  }

  Value StringMethod(const Text& text, const std::string& name, const Args& args) {
    const std::string& s = text.Bytes();
    Step(s.size() / 64u);
    const auto affix = [&](bool at_start) {
      const Value& wanted = NeedArg(args, 0, "", name);
      const auto matches = [&](const Value& v) {
        const std::string& part = NeedText(v, name.c_str()).Bytes();
        return part.size() <= s.size() && s.compare(at_start ? 0u : s.size() - part.size(), part.size(), part) == 0;
      };
      if (!wanted.IsList()) return matches(wanted);
      return std::any_of(wanted.list->items.begin(), wanted.list->items.end(), matches);
    };
    if (name == "strip" || name == "lstrip" || name == "rstrip") {
      return Of(Strip(text, args.Get(0, "chars"), name != "rstrip", name != "lstrip"));
    }
    if (name == "startswith") return Value::Bool(affix(true));
    if (name == "endswith") return Value::Bool(affix(false));
    if (name == "split" || name == "rsplit") {
      const Value* limit = args.Get(1, "maxsplit");
      return Split(text, args.Get(0, "sep"), limit != nullptr ? NeedInt(*limit, "split") : -1, name == "rsplit");
    }
    if (name == "replace") {
      const Value* limit = args.Get(2, "count");
      return Of(Replace(text, NeedText(NeedArg(args, 0, "old", name), "replace"),
                        NeedText(NeedArg(args, 1, "new", name), "replace"),
                        limit != nullptr && limit->type != Type::None ? NeedInt(*limit, "replace") : -1));
    }
    if (name == "upper" || name == "lower" || name == "capitalize") {
      Text out = text;
      if (name == "upper") {
        out.ToUpper(0, s.size());
      } else {
        out.ToLower(0, s.size());
        if (name == "capitalize" && !s.empty()) out.ToUpper(0, 1);
      }
      return Of(std::move(out));
    }
    if (name == "title") {
      Text out = text;
      out.ToLower(0, s.size());
      bool start = true;
      for (const Char& c : Chars(s)) {
        if (start && c.length == 1u) out.ToUpper(c.pos, 1);
        start = !IsLetter(c.cp);
      }
      return Of(std::move(out));
    }
    if (name == "join") return Of(Join(NeedArg(args, 0, "", name), text));
    if (name == "format") return Of(BraceFormat(text, args));
    if (name == "find" || name == "rfind" || name == "index" || name == "count") {
      const std::string& part = NeedText(NeedArg(args, 0, "", name), name.c_str()).Bytes();
      if (name == "count") {
        int64_t count = part.empty() ? static_cast<int64_t>(CountChars(s)) + 1 : 0;
        for (size_t at = 0; !part.empty() && (at = s.find(part, at)) != std::string::npos; at += part.size()) ++count;
        return Value::Int(count);
      }
      size_t start = 0;
      if (const Value* from = args.Get(1, "start"); from != nullptr && name != "rfind") {
        const std::vector<Char> chars = Chars(s);
        const int64_t size = static_cast<int64_t>(chars.size());
        const int64_t at = NeedInt(*from, "find");
        const int64_t clamped = std::max<int64_t>(at < 0 ? at + size : at, 0);
        if (clamped > size) return Value::Int(-1);
        start = clamped == size ? s.size() : chars[static_cast<size_t>(clamped)].pos;
      }
      const size_t at = name == "rfind" ? s.rfind(part) : s.find(part, start);
      if (at == std::string::npos && name == "index") throw Error("index does not find the text");
      return Value::Int(at == std::string::npos ? -1 : static_cast<int64_t>(CountChars(std::string_view(s).substr(0, at))));
    }
    if (name == "removeprefix" || name == "removesuffix") {
      const size_t size = NeedText(NeedArg(args, 0, "", name), name.c_str()).Bytes().size();
      if (!affix(name == "removeprefix")) return Of(text);
      return Of(text.Sub(name == "removeprefix" ? size : 0u, s.size() - size));
    }
    if (name == "partition" || name == "rpartition") {
      const Text& by = NeedText(NeedArg(args, 0, "", name), name.c_str());
      if (by.Bytes().empty()) throw Error("partition needs a separator that is not empty");
      const bool right = name == "rpartition";
      const size_t at = right ? s.rfind(by.Bytes()) : s.find(by.Bytes());
      if (at == std::string::npos) {
        return right ? NewList({Of(Text()), Of(Text()), Of(text)}, true) : NewList({Of(text), Of(Text()), Of(Text())}, true);
      }
      const size_t after = at + by.Bytes().size();
      return NewList({Of(text.Sub(0, at)), Of(text.Sub(at, after - at)), Of(text.Sub(after, s.size() - after))}, true);
    }
    if (name == "splitlines") {
      std::vector<Value> lines;
      for (size_t at = 0; at < s.size();) {
        const size_t end = std::min(s.find_first_of("\r\n", at), s.size());
        lines.push_back(Of(text.Sub(at, end - at)));
        at = end + (s.compare(end, 2, "\r\n") == 0 ? 2u : 1u);
      }
      return NewList(std::move(lines));
    }
    if (name == "zfill" || name == "ljust" || name == "rjust" || name == "center") {
      FormatSpec spec;
      spec.type = 's';
      spec.width = std::min<int64_t>(NeedInt(NeedArg(args, 0, "width", name), name.c_str()), 1000000);
      spec.align = name == "ljust" ? '<' : name == "center" ? '^' : '>';
      if (const Value* fill = args.Get(1, "fillchar")) spec.fill = NeedText(*fill, name.c_str()).Bytes();
      Text out;
      Value v = Of(text);
      if (name == "zfill") {
        spec.fill = "0";
        if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
          out.Append(text, 0, 1);
          v = Of(text.Sub(1, s.size() - 1u));
          --spec.width;
        }
      }
      if (name == "center") {  // unlike format, this puts an odd space on the left if the width is odd too
        const int64_t missing = spec.width - Length(v);
        if (missing > 0 && missing % 2 != 0 && spec.width % 2 != 0) {
          out.Append(spec.fill, true);
          --spec.width;
        }
      }
      AppendFormatted(out, v, spec);
      return Of(std::move(out));
    }
    if (name == "isupper" || name == "islower") return Value::Bool(HasCase(s, name == "isupper"));
    if (name == "isspace") return Value::Bool(AllChars(s, IsSpace));
    if (name == "isalpha") return Value::Bool(AllChars(s, IsLetter));
    const bool letters = name == "isalnum";
    const bool others = name == "isnumeric" || letters;
    return Value::Bool(AllChars(s, [&](uint32_t cp) {
      const unicode::CharClass c = ClassOf(cp);
      return c == unicode::CharClass::Digit || (others && c == unicode::CharClass::OtherNumber) || (letters && IsLetter(cp));
    }));
  }

  // ----- Filters -----

  // "a.b.0" as attribute of select, map and sort.
  Value AttributePath(const Value& v, const Value& path) {
    if (path.IsInt()) return Item(v, path);
    Value at = v;
    const std::string& s = NeedText(path, "an attribute").Bytes();
    for (size_t begin = 0; begin <= s.size();) {
      const size_t end = std::min(s.find('.', begin), s.size());
      const std::string part = s.substr(begin, end - begin);
      const bool number = !part.empty() && part.size() < 10u && std::all_of(part.begin(), part.end(), IsDigit);
      at = Item(at, number ? Value::Int(std::stoll(part)) : Of(part));
      begin = end + 1u;
    }
    return at;
  }

  static Args Rest(const Args& args, size_t skip) {
    Args rest = args;
    rest.positional.erase(rest.positional.begin(),
                          rest.positional.begin() + static_cast<std::ptrdiff_t>(std::min(skip, rest.positional.size())));
    return rest;
  }

  // What sorting and comparing look at: the attribute, with letters in lower case unless told otherwise.
  Value SortKey(const Value& item, const Value* attribute, bool case_sensitive) {
    Value key = attribute != nullptr && attribute->type != Type::None ? AttributePath(item, *attribute) : item;
    if (key.IsString() && !case_sensitive) return StringMethod(*key.text, "lower", {});
    return key;
  }

  static bool Flag(const Args& args, size_t index, std::string_view name) {
    const Value* v = args.Get(index, name);
    return v != nullptr && IsTrue(*v);
  }

  Value SortItems(const std::vector<Value>& items, const std::vector<Value>& keys, bool reverse) {
    std::vector<size_t> order(items.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      if (reverse) std::swap(a, b);
      // Undefined values are equal to each other, but cannot be ordered.
      return !(keys[a].IsUndefined() && keys[b].IsUndefined()) && Less(keys[a], keys[b]);
    });
    std::vector<Value> sorted;
    for (const size_t i : order) sorted.push_back(items[i]);
    return NewList(std::move(sorted));
  }

  Value ToJson(const Value& v, const Args& args) {
    JsonStyle style;
    // The first argument is ensure_ascii in transformers, and indent in Jinja2 itself.
    const Value* ascii = args.Get(99, "ensure_ascii");
    const Value* indent = args.Get(1, "indent");
    if (!args.positional.empty()) (args.positional[0].type == Type::Bool ? ascii : indent) = &args.positional[0];
    style.ensure_ascii = ascii != nullptr && IsTrue(*ascii);
    style.sort_keys = Flag(args, 3, "sort_keys");
    if (indent != nullptr && indent->type != Type::None) {
      style.multiline = true;
      style.item = Text(",", true);
      style.indent = indent->IsString()
                         ? indent->Bytes()
                         : std::string(static_cast<size_t>(std::clamp<int64_t>(NeedInt(*indent, "tojson"), 0, 64)), ' ');
    }
    if (const Value* separators = args.Get(2, "separators"); separators != nullptr && separators->type != Type::None) {
      if (!separators->IsList() || separators->list->items.size() != 2u) throw Error("tojson needs two separators");
      style.item = NeedText(separators->list->items[0], "tojson");
      style.colon = NeedText(separators->list->items[1], "tojson");
    }
    Text out;
    AppendJson(out, v, style, 0);
    return Of(std::move(out));
  }

  Value ToNumber(const Value& v, const Args& args, bool integer) {
    const Value* fallback = args.Get(0, "default");
    const Value otherwise = fallback != nullptr ? *fallback : integer ? Value::Int(0) : Value::Float(0.0);
    double d = 0.0;
    if (v.IsInt()) return integer ? Value::Int(v.AsInt()) : Value::Float(v.AsDouble());
    if (v.type == Type::Float) {
      d = v.number;
    } else if (v.IsString()) {
      std::string s = Strip(*v.text, nullptr, true, true).Bytes();
      s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
      const Value* base = integer ? args.Get(1, "base") : nullptr;
      if (base != nullptr && NeedInt(*base, "int") != 10) return ParseBase(s, NeedInt(*base, "int"), otherwise);
      const size_t sign = !s.empty() && (s[0] == '-' || s[0] == '+') ? 1u : 0u;
      if (integer && s.size() > sign && s.size() <= sign + 18u &&
          std::all_of(s.begin() + static_cast<std::ptrdiff_t>(sign), s.end(), IsDigit)) {
        return Value::Int(std::stoll(s));
      }
      if (!ParseDouble(s, d)) return otherwise;
    } else {
      return otherwise;
    }
    if (!integer) return Value::Float(d);
    return Fits(d) ? Value::Int(static_cast<int64_t>(d)) : otherwise;
  }

  static Value ParseBase(std::string s, int64_t base, const Value& otherwise) {
    if (base < 2 || base > 36) throw Error("int needs a base from 2 to 36");
    const bool negative = !s.empty() && s[0] == '-';
    if (negative) s.erase(0, 1);
    const char prefix = base == 16 ? 'x' : base == 8 ? 'o' : 'b';
    if (s.size() > 2u && s[0] == '0' && (s[1] | 32) == prefix && (base == 16 || base == 8 || base == 2)) s.erase(0, 2);
    if (s.empty()) return otherwise;
    int64_t n = 0;
    for (const char c : s) {
      const int digit = IsDigit(c) ? c - '0' : IsNameStart(c) && c != '_' ? (c | 32) - 'a' + 10 : 99;
      if (digit >= base || n > (std::numeric_limits<int64_t>::max() - digit) / base) return otherwise;
      n = n * base + digit;
    }
    return Value::Int(negative ? -n : n);
  }

  Value Round(const Value& v, const Args& args) {
    if (!v.IsNumber()) throw Error("round needs a number");
    const Value* precision = args.Get(0, "precision");
    const Value* method = args.Get(1, "method");
    const std::string how = method != nullptr ? NeedText(*method, "round").Bytes() : "common";
    const int64_t digits = precision != nullptr ? NeedInt(*precision, "round") : 0;
    if (digits < -300 || digits > 300) throw Error("round needs a smaller precision");
    if (how == "common") {
      if (v.IsInt() && digits >= 0) return Value::Int(v.AsInt());
      if (digits >= 0) {
        double d = 0.0;
        (void)ParseDouble(Fixed(v.number, static_cast<int>(digits)), d);
        return Value::Float(std::isfinite(v.number) ? d : v.number);
      }
    }
    const double scale = std::pow(10.0, static_cast<double>(digits));
    const double scaled = v.AsDouble() * scale;
    if (how != "common" && how != "ceil" && how != "floor") throw Error("unknown method for round");
    return Value::Float((how == "ceil" ? std::ceil(scaled) : how == "floor" ? std::floor(scaled) : std::nearbyint(scaled)) /
                        scale);
  }

  Text Indent(const Text& text, const Args& args) {
    const Value* width = args.Get(0, "width");
    Text by(std::string(4, ' '), true);
    if (width != nullptr) {
      by = width->IsString()
               ? *width->text
               : Text(std::string(static_cast<size_t>(std::clamp<int64_t>(NeedInt(*width, "indent"), 0, 1000)), ' '), true);
    }
    const bool first_line = Flag(args, 1, "first");
    const bool blank = Flag(args, 2, "blank");
    const std::string& s = text.Bytes();
    Text out;
    for (size_t at = 0; at <= s.size();) {
      const size_t end = std::min(s.find('\n', at), s.size());
      if (at == 0 ? first_line : (blank || end > at)) out.Append(by);
      out.Append(text, at, std::min(end + 1u, s.size()) - at);
      if (out.Bytes().size() > kMaxText) CheckText(out.Bytes().size());
      at = end + 1u;
    }
    return out;
  }

  Text Escape(const Text& text) {
    Text out;
    ForEachChar(text, [&](std::string_view bytes, uint32_t, bool mark) {
      switch (bytes[0]) {
        case '&': out.Append("&amp;", mark); break;
        case '<': out.Append("&lt;", mark); break;
        case '>': out.Append("&gt;", mark); break;
        case '"': out.Append("&#34;", mark); break;
        case '\'': out.Append("&#39;", mark); break;
        default: out.Append(bytes, mark); break;
      }
    });
    return out;
  }

  LITENPU_NOINLINE Value Filter(const std::string& name, const Value& v, const Args& args) {
    const Depth depth(*this);
    Step();
    if (name == "tojson") return ToJson(v, args);
    if (name == "trim") return Of(Strip(ToText(v), args.Get(0, "chars"), true, true));
    if (name == "length" || name == "count") return Value::Int(Length(v));
    if (name == "string" || name == "safe") return v.IsString() ? v : Of(ToText(v));
    if (name == "default" || name == "d") {
      const bool missing = v.IsUndefined() || (Flag(args, 1, "boolean") && !IsTrue(v));
      const Value* fallback = args.Get(0, "default_value");
      return !missing ? v : fallback != nullptr ? *fallback : Of(Text());
    }
    if (name == "items") {
      if (v.IsUndefined()) return NewList({});
      if (v.type != Type::Dict) throw Error(std::string("items needs a dict, not ") + TypeName(v.type));
      return DictMethod(v, name, {});
    }
    if (name == "int" || name == "float") return ToNumber(v, args, name == "int");
    if (name == "upper" || name == "lower" || name == "capitalize") return StringMethod(ToText(v), name, {});
    if (name == "replace") return StringMethod(ToText(v), name, args);
    if (name == "indent") return Of(Indent(ToText(v), args));
    if (name == "escape" || name == "e") return Of(Escape(ToText(v)));
    if (name == "title") {
      Text out = ToText(v);
      const std::string& s = out.Bytes();
      out.ToLower(0, s.size());
      for (size_t i = 0; i < s.size(); ++i) {
        if (i == 0 || IsSpaceByte(s[i - 1u]) || std::string_view("-({[<").find(s[i - 1u]) != std::string_view::npos) {
          out.ToUpper(i, 1);
        }
      }
      return Of(std::move(out));
    }
    if (name == "wordcount") return Value::Int(static_cast<int64_t>(Split(ToText(v), nullptr, -1, false).list->items.size()));
    if (name == "format") {
      return Of(PercentFormat(NeedText(v, "format"), args.named.empty() ? args.positional
                                                                        : std::vector<Value>{CallGlobal("dict", args)}));
    }
    if (name == "abs") {
      if (!v.IsNumber()) throw Error("abs needs a number");
      if (!v.IsInt()) return Value::Float(std::fabs(v.number));
      return v.AsInt() < 0 ? IntArithmetic(Kind::Subtract, 0, v.AsInt()) : Value::Int(v.AsInt());
    }
    if (name == "round") return Round(v, args);
    if (name == "attr") return Item(v, NeedArg(args, 0, "name", name));
    if (name == "from_json") {
      const Text& text = NeedText(v, "from_json");
      Json json;
      std::string error;
      if (!ParseJson(text.Bytes(), json, error)) throw Error(error);
      return FromJson(json, text.AllFromTemplate());
    }
    return ListFilter(name, v, args);
  }

  LITENPU_NOINLINE Value ListFilter(const std::string& name, const Value& v, const Args& args) {
    // As in Jinja2, these take anything that counts as false for an empty list, such as none.
    const bool lenient = name == "map" || name == "select" || name == "reject" || name == "selectattr" || name == "rejectattr";
    if (lenient && !IsTrue(v)) return NewList({});
    if (name == "select" || name == "reject" || name == "selectattr" || name == "rejectattr") {
      const bool by_attribute = name.size() > 6u;
      const bool wanted = name[0] == 's';
      if (by_attribute && args.positional.empty()) throw Error(name + " needs an attribute");
      const size_t test_at = by_attribute ? 1u : 0u;
      const bool has_test = args.positional.size() > test_at;
      const std::string test = has_test ? NeedText(args.positional[test_at], name.c_str()).Bytes() : "";
      const Args rest = Rest(args, test_at + 1u);
      std::vector<Value> kept;
      const Value list = ToList(v);
      for (const Value& item : list.list->items) {
        const Value subject = by_attribute ? AttributePath(item, args.positional[0]) : item;
        if ((has_test ? Test(test, subject, rest) : IsTrue(subject)) == wanted) kept.push_back(item);
      }
      return NewList(std::move(kept));
    }
    if (name == "map") {
      std::vector<Value> mapped;
      const Value list = ToList(v);
      const Value* attribute = args.positional.empty() ? args.Get(0, "attribute") : nullptr;
      if (attribute == nullptr && args.positional.empty()) throw Error("map needs a filter or an attribute");
      const std::string filter = attribute == nullptr ? NeedText(args.positional[0], "map").Bytes() : "";
      const Args rest = Rest(args, 1u);
      const Value* fallback = args.Get(99, "default");
      for (const Value& item : list.list->items) {
        Value result = attribute != nullptr ? AttributePath(item, *attribute) : Filter(filter, item, rest);
        if (attribute != nullptr && result.IsUndefined() && fallback != nullptr) result = *fallback;
        mapped.push_back(std::move(result));
      }
      return NewList(std::move(mapped));
    }
    if (name == "join") {
      const Value* attribute = args.Get(1, "attribute");
      const Value* separator = args.Get(0, "d");
      const Text by = separator != nullptr ? ToText(*separator) : Text();
      if (attribute == nullptr) return Of(Join(v, by));
      Args map;
      map.named.emplace_back("attribute", *attribute);
      return Of(Join(ListFilter("map", v, map), by));
    }
    if (name == "list") return v.IsList() ? NewList(v.list->items) : ToList(v);
    if (name == "first" || name == "last") {
      const Value list = ToList(v);
      if (list.list->items.empty()) return {};
      return name == "first" ? list.list->items.front() : list.list->items.back();
    }
    if (name == "reverse") {
      if (const Text* text = v.IsString() ? v.text.get() : nullptr) {
        std::vector<Char> chars = Chars(text->Bytes());
        Text out;
        for (auto c = chars.rbegin(); c != chars.rend(); ++c) out.Append(*text, c->pos, c->length);
        return Of(std::move(out));
      }
      std::vector<Value> items = ToList(v).list->items;
      std::reverse(items.begin(), items.end());
      return NewList(std::move(items));
    }
    if (name == "sort") {
      const std::vector<Value> items = ToList(v).list->items;
      const Value* attribute = args.Get(2, "attribute");
      const bool case_sensitive = Flag(args, 1, "case_sensitive");
      std::vector<Value> attributes;
      if (attribute != nullptr && attribute->IsString() && attribute->Bytes().find(',') != std::string::npos) {
        const Value comma = Of(",");
        attributes = Split(*attribute->text, &comma, -1, false).list->items;
      }
      std::vector<Value> keys;
      for (const Value& item : items) {
        if (attributes.empty()) {
          keys.push_back(SortKey(item, attribute, case_sensitive));
          continue;
        }
        std::vector<Value> parts;
        for (const Value& a : attributes) parts.push_back(SortKey(item, &a, case_sensitive));
        keys.push_back(NewList(std::move(parts)));
      }
      return SortItems(items, keys, Flag(args, 0, "reverse"));
    }
    if (name == "dictsort") {
      if (v.type != Type::Dict) throw Error("dictsort needs a dict");
      const std::vector<Value> items = DictMethod(v, "items", {}).list->items;
      const Value* by = args.Get(1, "by");
      const Value at = Value::Int(by != nullptr && NeedText(*by, "dictsort").Bytes() == "value" ? 1 : 0);
      std::vector<Value> keys;
      for (const Value& item : items) keys.push_back(SortKey(item, &at, Flag(args, 0, "case_sensitive")));
      return SortItems(items, keys, Flag(args, 2, "reverse"));
    }
    if (name == "min" || name == "max") {
      const Value list = ToList(v);
      const Value* attribute = args.Get(1, "attribute");
      Value best;
      Value best_key;
      bool first = true;
      for (const Value& item : list.list->items) {
        const Value key = SortKey(item, attribute, Flag(args, 0, "case_sensitive"));
        if (first || (name == "min" ? Less(key, best_key) : Less(best_key, key))) {
          best = item;
          best_key = key;
        }
        first = false;
      }
      return best;
    }
    if (name == "unique") {
      const Value list = ToList(v);
      std::vector<Value> kept;
      std::unordered_map<std::string, bool> seen;
      for (const Value& item : list.list->items) {
        const Value key = SortKey(item, args.Get(1, "attribute"), Flag(args, 0, "case_sensitive"));
        if (seen.emplace(KeyOf(key), true).second) kept.push_back(item);
      }
      return NewList(std::move(kept));
    }
    if (name == "sum") {
      const Value list = ToList(v);
      const Value* attribute = args.Get(0, "attribute");
      const Value* start = args.Get(1, "start");
      Value total = start != nullptr ? *start : Value::Int(0);
      for (const Value& item : list.list->items) {
        total = Arithmetic(Kind::Add, total,
                           attribute != nullptr && attribute->type != Type::None ? AttributePath(item, *attribute) : item);
      }
      return total;
    }
    throw Error("unknown or unsupported filter " + name);
  }

  // ----- Tests -----

  LITENPU_NOINLINE bool Test(const std::string& name, const Value& v, const Args& args) {
    if (name == "defined") return !v.IsUndefined();
    if (name == "undefined") return v.IsUndefined();
    if (name == "none") return v.type == Type::None;
    if (name == "string") return v.IsString();
    if (name == "mapping") return v.type == Type::Dict;
    if (name == "boolean") return v.type == Type::Bool;
    if (name == "true") return v.type == Type::Bool && v.boolean;
    if (name == "false") return v.type == Type::Bool && !v.boolean;
    if (name == "integer") return v.type == Type::Int;
    if (name == "float") return v.type == Type::Float;
    if (name == "number") return v.IsNumber();
    if (name == "iterable" || name == "sequence") {
      return v.IsUndefined() || v.IsString() || v.IsList() || v.type == Type::Dict ||
             (v.type == Type::Loop && name == "iterable");
    }
    if (name == "callable") return v.type == Type::Callable;
    if (name == "escaped") return false;
    if (name == "odd" || name == "even") return (NeedInt(v, name.c_str()) % 2 != 0) == (name == "odd");
    if (name == "lower" || name == "upper") return HasCase(ToText(v).Bytes(), name == "upper");
    const Value& other = NeedArg(args, 0, "", name);
    if (name == "divisibleby") {
      const int64_t by = NeedInt(other, "divisibleby");
      if (by == 0) throw Error("division by zero");
      return by == -1 || NeedInt(v, "divisibleby") % by == 0;
    }
    if (name == "in") return Contains(other, v);
    if (name == "sameas") return IsSame(v, other);
    if (name == "eq" || name == "equalto" || name == "==") return Equal(v, other);
    if (name == "ne" || name == "!=") return !Equal(v, other);
    if (name == "lt" || name == "lessthan" || name == "<") return Less(v, other);
    if (name == "gt" || name == "greaterthan" || name == ">") return Less(other, v);
    if (name == "le" || name == "<=") return !Less(other, v);
    if (name == "ge" || name == ">=") return !Less(v, other);
    throw Error("unknown or unsupported test " + name);
  }

  const int64_t now_;
  uint32_t line_ = 0;
  uint64_t steps_ = 0;
  size_t memory_ = 0;  // before the containers and scopes: their strings give memory back when destroyed
  int depth_ = 0;
  StackLimit stack_;
  int loop_depth_ = 0;
  Text* out_ = nullptr;
  std::vector<std::unique_ptr<List>> lists_;
  std::vector<std::unique_ptr<Dict>> dicts_;
  std::vector<std::unique_ptr<Loop>> loops_;
  std::vector<std::unique_ptr<Callable>> callables_;
  std::vector<std::unique_ptr<Scope>> scopes_;
  Scope root_;
};

}  // namespace

Template::Template() = default;
Template::~Template() = default;
Template::Template(Template&&) noexcept = default;
Template& Template::operator=(Template&&) noexcept = default;

bool Template::Parse(std::string_view source, std::string& error) {
  root_.reset();
  try {
    if (source.size() > kMaxSource) throw Error("the template is too long");
    root_ = Parser(Lexer(source).Run()).Run();
    return true;
  } catch (const Error& e) {
    error = ValidUtf8(e.what());
    return false;
  }
}

bool Template::Render(const std::vector<Variable>& variables, int64_t now, Text& out, std::string& error) const {
  out = Text();
  if (root_ == nullptr) {
    error = "there is no template";
    return false;
  }
  Interpreter interpreter(now);
  try {
    out = interpreter.Run(*root_, variables);
    return true;
  } catch (const Error& e) {
    error = "line " + std::to_string(interpreter.Line()) + ": " + ValidUtf8(e.what());
    return false;
  }
}

}  // namespace litenpu::llm::jinja
