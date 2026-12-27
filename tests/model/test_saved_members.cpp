// The members of a saved struct are read by position in src/model/save/fields.hpp: two of the same type in another order
// compile, and each is saved under the name of the other. This test reads the sources: the names in fields.hpp are those of
// the members, in the same order, and each is saved under its own name.
#include <doctest/doctest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <vector>

namespace {

using names = std::vector<std::string>;

std::string without_comments(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text.compare(i, 2, "//") == 0) {
      while (i < text.size() && text[i] != '\n') ++i;
    } else if (text.compare(i, 2, "/*") == 0) {
      i = text.find("*/", i + 2) + 1;
      continue;
    }
    if (i < text.size()) out += text[i];
  }
  return out;
}

// the text cut at `separator` where no bracket is open; a closed brace that no `;`, `,` or `=` follows ends a function
names parts_of(const std::string& text, char separator) {
  names out{""};
  int depth = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '{' || c == '(' || c == '<' || c == '[') ++depth;
    if (c == '}' || c == ')' || c == '>' || c == ']') --depth;
    if (c == separator && depth == 0) out.emplace_back();
    else out.back() += c;
    if (c == '}' && depth == 0 && separator == ';') {
      const auto next = text.find_first_not_of(" \t\r\n", i + 1);
      if (next != std::string::npos && text[next] != ';' && text[next] != ',') out.emplace_back();
    }
  }
  return out;
}

std::string last_name(std::string text) {
  text = text.substr(0, text.find_first_of("={"));
  static const std::regex name(R"((\w+)\s*(\[\w*\]\s*)?$)");
  std::smatch m;
  return std::regex_search(text, m, name) ? m[1].str() : "";
}

names members_of(const std::string& body) {
  static const std::regex skipped(R"(^\s*(using|static|friend|template|struct|enum|public:|private:)\b|\boperator\b)");
  names out;
  for (const std::string& statement : parts_of(body, ';')) {
    const std::string head = statement.substr(0, statement.find_first_of("={"));
    if (std::regex_search(statement, skipped) || head.find('(') != std::string::npos) continue;
    for (const std::string& one : parts_of(statement, ','))
      if (const std::string name = last_name(one); !name.empty()) out.push_back(name);
  }
  return out;
}

// the bodies of the structs of this name
names bodies_of(const std::string& type, const std::string& sources) {
  names out;
  const std::string head = "struct " + type;
  for (auto at = sources.find(head); at != std::string::npos; at = sources.find(head, at + 1)) {
    const auto next = sources.find_first_of(" ;{:", at + head.size());
    if (next != at + head.size() || sources[sources.find_first_of(";{", next)] != '{') continue;
    const auto first = sources.find('{', next) + 1;
    std::size_t end = first;
    for (int depth = 1; end < sources.size(); ++end) {
      depth += sources[end] == '{' ? 1 : sources[end] == '}' ? -1 : 0;
      if (depth == 0) break;
    }
    out.push_back(sources.substr(first, end - first));
  }
  return out;
}

std::string text_of(const names& all) {
  std::string out;
  for (const std::string& one : all) out += one + " ";
  return out;
}

}  // namespace

TEST_CASE("saved members: the names in fields.hpp are those of the structs, in their order") {
  const std::filesystem::path root = std::string(LAPLACE_REFERENCE_DIR) + "/../../..";
  std::string sources;
  for (const char* folder : {"include/laplace/model", "include/laplace/engine", "src/model"})
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root / folder))
      if (entry.path().extension() == ".hpp") sources += without_comments(entry.path());
  const std::string fields = without_comments(root / "src/model/save/fields.hpp");

  static const std::regex function(R"(void fields\(A& a, ([\w:]+)& v\) \{\s*(?:auto& \[([^\]]*)\] = v;)?)");
  static const std::regex saved(R"re(a\("(\w+)", (\w+)\))re");
  int structs = 0;
  bool whole_fit = false;
  for (auto m = std::sregex_iterator(fields.begin(), fields.end(), function); m != std::sregex_iterator(); ++m) {
    std::string type = (*m)[1].str();
    if (const auto colon = type.rfind(':'); colon != std::string::npos) type = type.substr(colon + 1);
    CAPTURE(type);
    if (!(*m)[2].matched) continue;  // saved member by member, by name
    names bound;
    for (const std::string& one : parts_of((*m)[2].str(), ',')) bound.push_back(last_name(one));
    const names bodies = bodies_of(type, sources);
    CHECK_FALSE(bodies.empty());
    bool found = false;
    for (const std::string& body : bodies) found = found || members_of(body) == bound;
    CHECK_MESSAGE(found, "fields.hpp: ", text_of(bound), "| struct: ", bodies.empty() ? "" : text_of(members_of(bodies.front())));

    const auto first = static_cast<std::size_t>(m->position() + m->length());
    const std::string body = fields.substr(first, fields.find("\n}", first) - first);
    names written;
    for (auto s = std::sregex_iterator(body.begin(), body.end(), saved); s != std::sregex_iterator(); ++s) {
      written.push_back((*s)[1].str());
      CHECK(((*s)[2].str() == written.back() || (*s)[2].str() == written.back() + "_bits"));
    }
    // a member that is not saved is named for what the reader does with it
    std::size_t next = 0;
    for (const std::string& one : bound) {
      if (next < written.size() && written[next] == one) ++next;
      else CHECK_MESSAGE(std::regex_search(body, std::regex("\\b" + one + "\\b")), one, " is neither saved nor named");
    }
    CHECK_MESSAGE(next == written.size(), "saved: ", text_of(written), "| bound: ", text_of(bound));
    ++structs;
    whole_fit = whole_fit || type == "fitted_model_data";
  }
  CHECK(whole_fit);
  CHECK(structs > 40);
}
