// Tests of the Jinja interpreter and of the JSON reader. The expected texts come from Python's Jinja2, set up as Hugging
// Face's transformers does it.

#include <iostream>
#include <string>
#include <vector>

#include "llm/jinja.hpp"
#include "llm/json.hpp"
#include "test_harness.hpp"

using namespace litenpu::llm;

namespace {

constexpr int64_t kTime = 1722042061;  // 2024-07-27 01:01:01

jinja::Text RenderText(const std::string& source, const std::string& variables = "{}") {
  Json json;
  std::string error;
  EXPECT_TRUE(ParseJson(variables, json, error));
  std::vector<jinja::Variable> list;
  for (const auto& [name, value] : json.object) list.push_back({name, value, false});
  jinja::Template t;
  jinja::Text out;
  if (!t.Parse(source, error) || !t.Render(list, kTime, out, error)) out.Append("ERROR " + error, true);
  return out;
}

std::string Render(const std::string& source, const std::string& variables = "{}") {
  return RenderText(source, variables).Bytes();
}

// Puts text that did not come from the template in brackets.
std::string Marked(const std::string& source, const std::string& variables) {
  const jinja::Text text = RenderText(source, variables);
  std::string out;
  size_t begin = 0;
  for (const auto& run : text.Runs()) {
    const std::string part = text.Bytes().substr(begin, run.end - begin);
    out += run.from_template ? part : "[" + part + "]";
    begin = run.end;
  }
  return out;
}

bool Fails(const std::string& source, const std::string& reason) {
  const std::string out = Render(source);
  const bool ok = out.rfind("ERROR ", 0) == 0 && out.find(reason) != std::string::npos;
  if (!ok) std::cerr << "expected an error with \"" << reason << "\", got " << out.substr(0, 200) << "\n";
  return ok;
}

std::string Repeat(const std::string& s, int n) {
  std::string out;
  for (int i = 0; i < n; ++i) out += s;
  return out;
}

}  // namespace

TEST_CASE(JinjaWhitespace) {
  EXPECT_EQ(Render("a\n  {% if true %}\n  b\n  {% endif %}\nc\n"), "a\n  b\nc");
  EXPECT_EQ(Render("a  {{- 1 -}}  b"), "a1b");
  EXPECT_EQ(Render("a {%- if true -%} b {%- endif %} c"), "ab c");
  EXPECT_EQ(Render("x{# note #}\ny {#- note -#} z"), "xyz");
  EXPECT_EQ(Render("{% raw %}{{ x }}{% endraw %}"), "{{ x }}");
}

TEST_CASE(JinjaExpressions) {
  EXPECT_EQ(Render("{{ 1 + 2 * 3 }} {{ 7 // 2 }} {{ -7 // 2 }} {{ -7 % 3 }} {{ 7 / 2 }} {{ 2 ** 3 }}"), "7 3 -4 2 3.5 8");
  EXPECT_EQ(Render("{{ 'a' ~ 1 ~ none ~ true }} {{ 'b' + 'c' }} {{ 'ab' * 2 }}"), "a1NoneTrue bc abab");
  EXPECT_EQ(Render("{{ 1 < 2 < 3 }} {{ 'a' in 'cat' }} {{ 4 not in [1] }} {{ not 0 }}"), "True True True True");
  EXPECT_EQ(Render("{{ 'x' if false else 'y' }}{{ 'x' if false }}|{{ none or 'd' }}"), "y|d");
  // Outside of the macro, because MSVC would change the escapes in a raw string there.
  const char* text_and_list = R"({"s": "h\u00e9j", "l": [1, "a", null]})";
  EXPECT_EQ(Render("{{ s[1:] }} {{ s[::-1] }} {{ s[-1] }} {{ l[:-1] }}", text_and_list),
            "\xC3\xA9j j\xC3\xA9h j [1, 'a']");
  EXPECT_EQ(Render("{{ {'a': [1.0, none], 'b': \"it's\"} }}"), "{'a': [1.0, None], 'b': \"it's\"}");
  EXPECT_EQ(Render("{{ missing }}|{{ missing is defined }}|{{ d.x is defined }}", R"({"d": {"x": 1}})"), "|False|True");
}

TEST_CASE(JinjaStatements) {
  EXPECT_EQ(Render("{% for x in l if x > 1 %}{{ loop.index }}/{{ loop.length }}:{{ x }}{{ ',' if not loop.last }}"
                   "{% else %}none{% endfor %}",
                   R"({"l": [1, 2, 3]})"),
            "1/2:2,2/2:3");
  EXPECT_EQ(Render("{% for i in range(9) %}{% if i == 1 %}{% continue %}{% endif %}{% if i == 3 %}{% break %}{% endif %}"
                   "{{ i }}{% endfor %}"),
            "02");
  EXPECT_EQ(Render("{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}", R"({"d": {"b": 1, "a": 2}})"), "b=1;a=2;");
  EXPECT_EQ(Render("{% set n = namespace(i=0) %}{% for x in [1, 2] %}{% set n.i = n.i + x %}{% endfor %}{{ n.i }}"), "3");
  EXPECT_EQ(Render("{% set x = 1 %}{% for i in [2] %}{% set x = i %}{% endfor %}{{ x }}"), "1");
  EXPECT_EQ(Render("{% macro m(a, b='z') %}<{{ a }}{{ b }}>{% endmacro %}{{ m('x') }}{{ m(b=1, a=2) }}"), "<xz><21>");
  EXPECT_EQ(Render("{% macro m() %}({{ caller() }}){% endmacro %}{% call m() %}in{% endcall %}"), "(in)");
  EXPECT_EQ(Render("{% set t %}a{{ 1 }}{% endset %}{{ t|upper }}{% filter trim %}  b {% endfilter %}"), "A1b");
  EXPECT_EQ(Render("{% generation %}x{% endgeneration %}"), "x");
}

TEST_CASE(JinjaFiltersAndMethods) {
  const char* dict = R"({"d": {"k": "<\u00e9\n", "n": [1.5, true, null]}})";
  EXPECT_EQ(Render("{{ d|tojson }} {{ d|tojson(indent=2) }}", dict),
            "{\"k\": \"<\xC3\xA9\\n\", \"n\": [1.5, true, null]} "
            "{\n  \"k\": \"<\xC3\xA9\\n\",\n  \"n\": [\n    1.5,\n    true,\n    null\n  ]\n}");
  EXPECT_EQ(Render("{{ l|map(attribute='a')|join('-') }} {{ l|selectattr('a', 'equalto', 2)|list|length }}",
                   R"({"l": [{"a": 1}, {"a": 2}]})"),
            "1-2 1");
  EXPECT_EQ(Render("{{ ' a b '.strip().split(' ') }} {{ 'a</think>b'.split('</think>')[-1] }} {{ 'ab'.replace('a', 'x') }}"),
            "['a', 'b'] b xb");
  EXPECT_EQ(Render("{{ 'ab'.startswith('a') }} {{ 'x'|default('y') }} {{ q|default('y') }} {{ ''|default('z', true) }}"),
            "True x y z");
  EXPECT_EQ(Render("{{ d.get('q', 5) }} {{ d.keys()|list }} {{ '%s-%d' % ('a', 3) }}", R"({"d": {"k": 1}})"), "5 ['k'] a-3");
  EXPECT_EQ(Render("{{ strftime_now('%d %b %Y') }}"), "27 Jul 2024");
}

// In a list, characters that cannot be printed are escaped as Python does.
TEST_CASE(JinjaQuotesTextLikePython) {
  const std::string escaped =
      "['\\x00\\x1b\\x7f\\x85\\xa0\\xad\\u200b\\u200d\\u2028\\u3000\\ue000\\ufeff\\u0378\\U000e0001']";
  const std::string escapes =
      R"({"l": ["\u0000\u001b\u007f\u0085\u00a0\u00ad\u200b\u200d\u2028\u3000\ue000\ufeff\u0378\udb40\udc01"]})";
  EXPECT_EQ(Render("{{ l }}", escapes), escaped);
  EXPECT_EQ(Render("{{ l }}", "{\"l\": [\" ~\xC2\xA1\xC3\xA9\xE4\xB8\xAD\xCC\x81\xF0\x9F\x9A\x80\"]}"),
            "[' ~\xC2\xA1\xC3\xA9\xE4\xB8\xAD\xCC\x81\xF0\x9F\x9A\x80']");
}

TEST_CASE(JinjaErrorsNameTheLineAndTheReason) {
  EXPECT_EQ(Render("a\n{{ raise_exception('Bad roles') }}"), "ERROR line 2: Bad roles");
  EXPECT_TRUE(Fails("{% if 1 %}", "line 1"));
  EXPECT_TRUE(Fails("{{ 'a' + 1 }}", "line 1"));
  EXPECT_TRUE(Fails("{{ missing.x }}", "undefined"));
  EXPECT_TRUE(Fails("{% include 'x' %}", "include"));
  EXPECT_TRUE(Fails("{{ 1|nosuchfilter }}", "nosuchfilter"));
}

TEST_CASE(JinjaStopsHostileTemplates) {
  EXPECT_TRUE(Fails("{% macro m(n) %}{{ m(n + 1) }}{% endmacro %}{{ m(0) }}", "nested too deeply"));
  EXPECT_TRUE(Fails("{{ " + Repeat("(", 100000) + "1" + Repeat(")", 100000) + " }}", "nested too deeply"));
  EXPECT_TRUE(Fails("{{ 1" + Repeat("+1", 100000) + " }}", "nested too deeply"));
  // The parser finds this by itself: the expression is never evaluated.
  EXPECT_TRUE(Fails("{% if false %}{{ 1" + Repeat("+1", 1000) + " }}{% endif %}", "nested too deeply"));
  EXPECT_TRUE(Fails("{{ 1" + Repeat("|int", 100000) + " }}", "nested too deeply"));
  EXPECT_TRUE(Fails(Repeat("{% if 1 %}", 100000), "nested too deeply"));
  EXPECT_TRUE(Fails("{% set l = [] %}{% set _ = l.append(l) %}{{ l }}", "nested too deeply"));
  EXPECT_TRUE(Fails("{% set d = {} %}{% set _ = d.update({'a': d}) %}{{ d|tojson }}", "nested too deeply"));
  EXPECT_TRUE(Fails("{{ 'a' * 1000000000000 }}", "too long"));
  EXPECT_TRUE(Fails("{{ range(100000000000)|length }}", "too long"));
  EXPECT_TRUE(Fails("{% set n = namespace(l=[1, 2]) %}{% for i in range(99) %}{% set n.l = n.l + n.l %}{% endfor %}",
                    "memory"));
  EXPECT_TRUE(Fails("{{ (-9223372036854775807 - 1) // -1 }}", "too large"));
}

TEST_CASE(JinjaMarksTextFromTheTemplate) {
  EXPECT_EQ(Marked("<s>{{ x }}</s>", R"({"x": "hi"})"), "<s>[hi]</s>");
  // The mark survives everything that a template can do with a text.
  EXPECT_EQ(Marked("{% set t = '<' ~ x ~ '>' %}{{ t|trim }}{{ t[1:] }}{{ t|replace('h', 'H') }}", R"({"x": "hi"})"),
            "<[hi]>[hi]><H[i]>");
  EXPECT_EQ(Marked("{{ [x, 'b']|join(',') }}{{ x|upper }}{{ '%s!' % x }}", R"({"x": "hi"})"), "[hi],b[HIhi]!");
  EXPECT_EQ(Marked("{{ x.split('i')[0] }}|{{ x|tojson }}|{{ {'k': x} }}", R"({"x": "hi"})").find("[h]|"), size_t{0});
  EXPECT_EQ(Marked("{% macro m(a) %}<{{ a }}>{% endmacro %}{{ m(x) }}", R"({"x": "hi"})"), "<[hi]>");
  EXPECT_EQ(Marked("{% for k in d %}{{ k }}{% endfor %}", R"({"d": {"<s>": 1}})"), "[<s>]");
}

TEST_CASE(JsonReadsAndWrites) {
  const auto round = [](const std::string& text) {
    Json json;
    std::string error;
    return ParseJson(text, json, error) ? JsonToString(json) : "ERROR";
  };
  const char* json = R"( {"b": [1, -2.50, 1e3, true, null], "a": "\ud83d\ude00\n\"" } )";
  EXPECT_EQ(round(json),
            "{\"b\": [1, -2.5, 1000.0, true, null], \"a\": \"\xF0\x9F\x98\x80\\n\\\"\"}");
  for (const char* bad : {"", "{", "[1,]", "{\"a\":}", "01", "1 2", "\"\\x\"", "\"a", "nul", "{a: 1}", "[1", "\"\n\""}) {
    EXPECT_EQ(round(bad), "ERROR");
  }
  EXPECT_EQ(round(Repeat("[", 100000)), "ERROR");
}

int main() { return litenpu_test::RunAll("test_jinja"); }
