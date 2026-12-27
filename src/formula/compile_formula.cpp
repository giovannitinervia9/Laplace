// Host compiler for textual formulas using SymEngine for symbolic differentiation and CSE.
#include <laplace/formula/compile_formula.hpp>
#include <laplace/formula/substitute.hpp>

#include <symengine/add.h>
#include <symengine/basic.h>
#include <symengine/constants.h>
#include <symengine/eval_double.h>
#include <symengine/functions.h>
#include <symengine/integer.h>
#include <symengine/infinity.h>
#include <symengine/mul.h>
#include <symengine/nan.h>
#include <symengine/number.h>
#include <symengine/pow.h>
#include <symengine/rational.h>
#include <symengine/real_double.h>
#include <symengine/symbol.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laplace::formula {
namespace {

using namespace SymEngine;

// The functions of a formula. The primitives come last, in the order of formula_primitive.
constexpr const char* function_names[] = {
    "exp",   "log",     "log1p",    "expm1", "sqrt",     "sin",    "cos",    "erfc",            "plogis",
    "pnorm", "pgumbel", "pcloglog", "tanh",  "softplus", "lgamma", "exprel", "reciprocal_gamma"};
constexpr int first_primitive = 8;

const char* primitive_name(formula_primitive p) { return function_names[first_primitive + static_cast<int>(p)]; }

// Position of a name in function_names, or -1.
int find_function(const std::string& name) {
  const auto it = std::find(std::begin(function_names), std::end(function_names), name);
  return it == std::end(function_names) ? -1 : static_cast<int>(it - std::begin(function_names));
}

std::string format_name_list(const std::vector<std::string>& names) {
  if (names.empty()) return "none";
  std::string out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) out += ", ";
    out += names[i];
  }
  return out;
}

// Primitive wrapper whose name encodes kind and derivative order so SymEngine
// equality and hashing distinguish different orders of the same primitive.
class prim_function : public FunctionWrapper {
public:
  formula_primitive kind;
  int order;

  prim_function(formula_primitive k, int ord, const RCP<const Basic>& arg)
      : FunctionWrapper(std::string(primitive_name(k)) + "@" + std::to_string(ord), {arg}), kind(k), order(ord) {}

  RCP<const Basic> create(const vec_basic& v) const override {
    if (v.size() != 1) throw std::runtime_error("primitive expects one argument");
    return make_rcp<const prim_function>(kind, order, v[0]);
  }

  RCP<const Number> eval(long) const override {
    throw std::runtime_error("prim_function::eval is not supported");
  }

  RCP<const Basic> diff_impl(const RCP<const Symbol>& s) const override {
    const RCP<const Basic>& arg = get_vec()[0];
    const RCP<const Basic> darg = arg->diff(s);
    if (eq(*darg, *zero)) return zero;
    if (kind == formula_primitive::pnorm && order == 0) {
      const RCP<const Basic> half = div(one, integer(2));
      const RCP<const Basic> exponent = mul(neg(half), pow(arg, integer(2)));
      const RCP<const Basic> inv_sqrt_2pi = pow(mul(integer(2), pi), neg(half));
      return mul({SymEngine::exp(exponent), inv_sqrt_2pi, darg});
    }
    return mul(make_rcp<const prim_function>(kind, order + 1, arg), darg);
  }
};

// Wrapper for log1p, expm1, erfc, sin and cos. SymEngine has no log1p and no expm1; it rewrites erfc(-u) as
// 2 - erfc(u), which cancels where erfc(-u) is small; and its sin and cos never return when the argument is a
// FunctionWrapper.
class elem_function : public FunctionWrapper {
public:
  elem_function(const std::string& name, const RCP<const Basic>& arg) : FunctionWrapper(name, {arg}) {}

  RCP<const Basic> create(const vec_basic& v) const override {
    if (v.size() != 1) throw std::runtime_error(get_name() + " expects one argument");
    return make_rcp<const elem_function>(get_name(), v[0]);
  }

  RCP<const Number> eval(long) const override {
    throw std::runtime_error("elem_function::eval is not supported");
  }

  RCP<const Basic> diff_impl(const RCP<const Symbol>& s) const override {
    const RCP<const Basic>& arg = get_vec()[0];
    const RCP<const Basic> darg = arg->diff(s);
    if (eq(*darg, *zero)) return zero;
    if (get_name() == "log1p") return mul(pow(add(one, arg), minus_one), darg);
    if (get_name() == "expm1") return mul(SymEngine::exp(arg), darg);
    if (get_name() == "sin") return mul(make_rcp<const elem_function>("cos", arg), darg);
    if (get_name() == "cos") return mul({minus_one, make_rcp<const elem_function>("sin", arg), darg});
    const RCP<const Basic> scale = mul(integer(-2), pow(pi, div(minus_one, integer(2))));
    return mul({scale, SymEngine::exp(neg(pow(arg, integer(2)))), darg});
  }
};

// General power and its mixed partial derivatives D_{j,k} = d^(j+k) u^e / du^j de^k.
class power_function : public FunctionWrapper {
public:
  int j;
  int k;

  power_function(int j_, int k_, const RCP<const Basic>& u, const RCP<const Basic>& e)
      : FunctionWrapper("power@" + std::to_string(j_) + "@" + std::to_string(k_), {u, e}), j(j_), k(k_) {}

  RCP<const Basic> create(const vec_basic& v) const override {
    if (v.size() != 2) throw std::runtime_error("power_function expects two arguments");
    return make_rcp<const power_function>(j, k, v[0], v[1]);
  }

  RCP<const Number> eval(long) const override {
    throw std::runtime_error("power_function::eval is not supported");
  }

  RCP<const Basic> diff_impl(const RCP<const Symbol>& s) const override {
    const RCP<const Basic>& u = get_vec()[0];
    const RCP<const Basic>& e = get_vec()[1];
    vec_basic terms;

    const RCP<const Basic> de = e->diff(s);
    if (!eq(*de, *zero)) {
      terms.push_back(mul(make_rcp<const power_function>(j, k + 1, u, e), de));
    }

    if (j == 0 && (is_a<Mul>(*u) || is_a<Pow>(*u))) {
      // The logarithmic derivative of u, by its factors: one that does not depend on s, such as a data column equal
      // to zero, never enters a division.
      const vec_basic factors = is_a<Mul>(*u) ? u->get_args() : vec_basic{u};
      vec_basic dlog_terms;
      for (const auto& a : factors) {
        const RCP<const Basic> da = a->diff(s);
        if (!eq(*da, *zero)) dlog_terms.push_back(mul(da, pow(a, minus_one)));
      }
      if (!dlog_terms.empty()) {
        const RCP<const Basic> dlog = add(dlog_terms);
        RCP<const Basic> coeff = mul(e, make_rcp<const power_function>(0, k, u, e));
        if (k > 0) {
          coeff = add(coeff, mul(integer(k), make_rcp<const power_function>(0, k - 1, u, e)));
        }
        terms.push_back(mul(coeff, dlog));
      }
    } else {
      const RCP<const Basic> du = u->diff(s);
      if (!eq(*du, *zero)) {
        terms.push_back(mul(make_rcp<const power_function>(j + 1, k, u, e), du));
      }
    }

    if (terms.empty()) return zero;
    return add(terms);
  }
};

std::string opaque_name(int function, const std::vector<int>& alpha) {
  std::string out = "@o" + std::to_string(function) + "_";
  for (std::size_t i = 0; i < alpha.size(); ++i) {
    if (i > 0) out += "_";
    out += std::to_string(alpha[i]);
  }
  return out;
}

// Unexpanded library function or smooth term whose partial derivatives become data leaves after differentiation.
class opaque_function : public FunctionWrapper {
public:
  int function;
  std::vector<int> alpha;

  opaque_function(int fn, std::vector<int> a, const vec_basic& args)
      : FunctionWrapper(opaque_name(fn, a), args), function(fn), alpha(std::move(a)) {}

  RCP<const Basic> create(const vec_basic& v) const override {
    return make_rcp<const opaque_function>(function, alpha, v);
  }

  RCP<const Number> eval(long) const override {
    throw std::runtime_error("opaque_function::eval is not supported");
  }

  RCP<const Basic> diff_impl(const RCP<const Symbol>& s) const override {
    const vec_basic& args = get_vec();
    vec_basic terms;
    for (std::size_t j = 0; j < args.size(); ++j) {
      const RCP<const Basic> darg = args[j]->diff(s);
      if (eq(*darg, *zero)) continue;
      std::vector<int> next_alpha = alpha;
      const auto pos = std::lower_bound(next_alpha.begin(), next_alpha.end(), static_cast<int>(j));
      next_alpha.insert(pos, static_cast<int>(j));
      terms.push_back(mul(make_rcp<const opaque_function>(function, std::move(next_alpha), args), darg));
    }
    if (terms.empty()) return zero;
    return add(terms);
  }
};

// True when e holds no symbol and none of the function nodes above, so that SymEngine::eval_double can evaluate it.
bool is_evaluable_constant(const RCP<const Basic>& e) {
  if (is_a<Symbol>(*e) || is_a_sub<FunctionWrapper>(*e)) return false;
  for (const auto& a : e->get_args()) {
    if (!is_evaluable_constant(a)) return false;
  }
  return true;
}

// Value of an evaluable constant, NaN when SymEngine refuses to evaluate it (a complex number, an unsigned infinity).
double constant_value(const RCP<const Basic>& e) {
  try {
    return SymEngine::eval_double(*e);
  } catch (const std::exception&) {
    return std::numeric_limits<double>::quiet_NaN();
  }
}

// Replaces a constant that has no finite real value by NaN as soon as it is built, so that no later operation can
// bring it back to a real number, as the square of sqrt(-1) would. A constant that only overflows a double is kept.
RCP<const Basic> settle_constant(const RCP<const Basic>& e) {
  if (is_evaluable_constant(e) && (is_a<Infty>(*e) || std::isnan(constant_value(e)))) return Nan;
  return e;
}

// Bits of the exact numbers that SymEngine would raise to a power together with u, for an exponent of one.
double numeric_bits(const RCP<const Basic>& u) {
  if (is_a<Integer>(*u)) return std::log2(std::max(1.0, std::fabs(constant_value(u))));
  if (is_a<Rational>(*u)) {
    const auto& r = down_cast<const Rational&>(*u);
    return std::max(numeric_bits(r.get_num()), numeric_bits(r.get_den()));
  }
  double bits = 0.0;
  if (is_a<Mul>(*u)) {
    for (const auto& a : u->get_args()) bits += numeric_bits(a);
  } else if (is_a<Pow>(*u)) {
    const auto& pw = down_cast<const Pow&>(*u);
    if (is_a_Number(*pw.get_exp())) bits = numeric_bits(pw.get_base()) * std::fabs(constant_value(pw.get_exp()));
  }
  return bits;
}

RCP<const Basic> make_power(const RCP<const Basic>& u, const RCP<const Basic>& e) {
  if (is_a<Integer>(*e) || (is_evaluable_constant(u) && is_evaluable_constant(e))) {
    if (is_number_and_zero(*u) && constant_value(e) < 0.0) return Nan;
    // SymEngine forms the powers of integers exactly. One that leaves the range of a double, or that SymEngine
    // refuses (an exponent whose denominator is too long), is evaluated with the row instead.
    constexpr double max_bits = 1024.0;
    if (!(numeric_bits(u) * std::fabs(constant_value(e)) > max_bits)) {
      try {
        return settle_constant(SymEngine::pow(u, e));
      } catch (const std::exception&) {
      }
    }
  } else if (eq(*u, *E)) {
    return SymEngine::exp(e);
  }
  return make_rcp<const power_function>(0, 0, u, e);
}

// Exact form of a literal: an integer, or a decimal fraction n / 10^m, when the double determines one.
RCP<const Basic> number_to_symengine(double v) {
  constexpr double two53 = 9007199254740992.0;  // 2^53
  if (std::trunc(v) == v && std::fabs(v) < two53) {
    return integer(static_cast<std::int64_t>(v));
  }
  double p10 = 1.0;
  for (int m = 1; m <= 22; ++m) {
    p10 *= 10.0;
    const double n = std::round(v * p10);
    if (std::fabs(n) < two53 && (n / p10) == v) {
      return SymEngine::div(integer(static_cast<std::int64_t>(n)),
                            SymEngine::pow(SymEngine::integer(10), SymEngine::integer(m)));
    }
  }
  return SymEngine::real_double(v);
}

bool is_ascii_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }

bool is_name_start(const std::string& s, std::size_t pos) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  if (is_ascii_letter(c) || c == '_' || c >= 0x80) return true;
  if (c == '.' && pos + 1 < s.size()) {
    const unsigned char next = static_cast<unsigned char>(s[pos + 1]);
    return is_ascii_letter(next) || next == '_';
  }
  return false;
}

bool is_name_continue(unsigned char c) {
  return is_ascii_letter(c) || is_ascii_digit(c) || c == '_' || c == '.' || c >= 0x80;
}

bool is_number_start(const std::string& s, std::size_t pos) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  if (is_ascii_digit(c)) return true;
  if (c == '.' && pos + 1 < s.size()) {
    return is_ascii_digit(static_cast<unsigned char>(s[pos + 1]));
  }
  return false;
}

struct parser {
  const std::string& text;
  const std::vector<std::string>& params;
  const std::vector<std::string>& data;
  const std::unordered_map<std::string, RCP<const Basic>>& declared;
  std::size_t pos = 0;
  int depth = 0;  // number of parse_unary calls that are open

  void skip_ws() {
    while (pos < text.size()) {
      const char c = text[pos];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos;
      } else {
        break;
      }
    }
  }

  [[noreturn]] void syntax_error(std::size_t at, const std::string& reason) const {
    throw std::invalid_argument("formula: does not parse at character " + std::to_string(at + 1) + ": " + reason);
  }

  RCP<const Basic> parse_all() {
    skip_ws();
    if (pos == text.size()) syntax_error(pos, "empty formula");
    RCP<const Basic> expr = parse_add();
    skip_ws();
    if (pos < text.size()) syntax_error(pos, "unexpected token");
    return expr;
  }

  RCP<const Basic> parse_add() {
    RCP<const Basic> lhs = parse_mul();
    for (;;) {
      skip_ws();
      if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
        const char op = text[pos++];
        RCP<const Basic> rhs = parse_mul();
        lhs = settle_constant(op == '+' ? SymEngine::add(lhs, rhs) : SymEngine::sub(lhs, rhs));
      } else {
        break;
      }
    }
    return lhs;
  }

  RCP<const Basic> parse_mul() {
    RCP<const Basic> lhs = parse_unary();
    for (;;) {
      skip_ws();
      if (pos < text.size() && text[pos] == '*' && !(pos + 1 < text.size() && text[pos + 1] == '*')) {
        ++pos;
        lhs = settle_constant(SymEngine::mul(lhs, parse_unary()));
      } else if (pos < text.size() && text[pos] == '/') {
        ++pos;
        lhs = settle_constant(SymEngine::mul(lhs, make_power(parse_unary(), minus_one)));
      } else {
        break;
      }
    }
    return lhs;
  }

  // Every nesting of a formula goes through this function, so its limit bounds the recursion of the parser and of
  // SymEngine on the expression.
  RCP<const Basic> parse_unary() {
    constexpr int max_depth = 256;
    skip_ws();
    if (depth == max_depth) syntax_error(pos, "nested too deeply");
    ++depth;
    RCP<const Basic> value;
    if (pos < text.size() && text[pos] == '+') {
      ++pos;
      value = parse_unary();
    } else if (pos < text.size() && text[pos] == '-') {
      ++pos;
      value = SymEngine::neg(parse_unary());
    } else {
      value = parse_power();
    }
    --depth;
    return value;
  }

  RCP<const Basic> parse_power() {
    RCP<const Basic> base = parse_primary();
    skip_ws();
    if (pos < text.size() && text[pos] == '^') {
      ++pos;
      return make_power(base, parse_unary());
    }
    if (pos + 1 < text.size() && text[pos] == '*' && text[pos + 1] == '*') {
      pos += 2;
      return make_power(base, parse_unary());
    }
    return base;
  }

  RCP<const Basic> parse_primary() {
    skip_ws();
    if (pos == text.size()) syntax_error(pos, "expected expression");

    if (text[pos] == '(') {
      ++pos;
      RCP<const Basic> inner = parse_add();
      skip_ws();
      if (pos == text.size() || text[pos] != ')') syntax_error(pos, "')' expected");
      ++pos;
      return inner;
    }

    if (is_number_start(text, pos)) {
      double val = 0.0;
      const char* first = text.data() + pos;
      const char* last = text.data() + text.size();
      const auto res = std::from_chars(first, last, val, std::chars_format::general);
      if (res.ec == std::errc::result_out_of_range) syntax_error(pos, "number out of range");
      pos = static_cast<std::size_t>(res.ptr - text.data());
      return number_to_symengine(val);
    }

    if (is_name_start(text, pos)) {
      const std::size_t start = pos;
      ++pos;
      while (pos < text.size() && is_name_continue(static_cast<unsigned char>(text[pos]))) {
        ++pos;
      }
      const std::size_t name_end = pos;
      const std::string name = text.substr(start, name_end - start);
      skip_ws();
      if (pos < text.size() && text[pos] == '(') {
        const int function = find_function(name);
        if (function < 0) {
          throw std::invalid_argument("formula: unknown function '" + name + "'; the functions are " +
                                      format_name_list({std::begin(function_names), std::end(function_names)}));
        }
        ++pos;
        RCP<const Basic> arg = parse_add();
        skip_ws();
        if (pos == text.size() || text[pos] != ')') syntax_error(pos, "')' expected");
        ++pos;
        return build_function(function, arg);
      }

      const auto it = declared.find(name);
      if (it != declared.end()) return it->second;
      if (name == "pi") return SymEngine::pi;
      if (find_function(name) >= 0) syntax_error(name_end, "'(' expected");

      throw std::invalid_argument("formula: unknown name '" + name + "'; the parameters are " +
                                  format_name_list(params) + " and the data columns are " + format_name_list(data));
    }

    syntax_error(pos, "unexpected character");
  }

  // Applies the function at a position of function_names.
  static RCP<const Basic> build_function(int function, const RCP<const Basic>& arg) {
    if (function >= first_primitive) {
      return make_rcp<const prim_function>(static_cast<formula_primitive>(function - first_primitive), 0, arg);
    }
    const std::string name = function_names[function];
    if (name == "sqrt") return make_power(arg, div(one, integer(2)));
    if (name == "exp") return settle_constant(SymEngine::exp(arg));
    if (name == "sin" && is_evaluable_constant(arg)) return settle_constant(SymEngine::sin(arg));
    if (name == "cos" && is_evaluable_constant(arg)) return settle_constant(SymEngine::cos(arg));
    if (name == "log") {
      // SymEngine splits the logarithm of a fraction into a difference, which cancels near one.
      if (is_a<Rational>(*arg)) return settle_constant(make_rcp<const Log>(arg));
      return settle_constant(SymEngine::log(arg));
    }
    return make_rcp<const elem_function>(name, arg);
  }
};

enum class ir_kind : int { constant, data, param, op };

struct ir_node {
  ir_kind kind;
  formula_op op = formula_op::add;
  int a = 0;
  int b = 0;
  int code = 0;
  double c = 0.0;
};

bool uses_b(formula_op op) {
  return op == formula_op::add || op == formula_op::mul || op == formula_op::power;
}

using vn_key = std::tuple<int, int, int, int, int, std::uint64_t>;

struct emitter {
  std::vector<ir_node> ir;
  const std::unordered_map<std::string, int>& param_index;
  const std::unordered_map<std::string, int>& data_index;
  std::map<RCP<const Basic>, int, RCPBasicKeyLess> memo;
  std::map<vn_key, int> vn;
  const RCP<const Basic> half = div(one, integer(2));

  bool is_const_val(int reg, double val) const {
    return ir[reg].kind == ir_kind::constant && ir[reg].c == val;
  }

  int push_leaf(ir_kind kind, int idx, double val) {
    const std::uint64_t bits = (kind == ir_kind::constant) ? std::bit_cast<std::uint64_t>(val) : 0ULL;
    const vn_key key{static_cast<int>(kind), 0, idx, 0, 0, bits};
    const auto it = vn.find(key);
    if (it != vn.end()) return it->second;
    const int reg = static_cast<int>(ir.size());
    ir.push_back(ir_node{kind, formula_op::add, idx, 0, 0, val});
    vn.emplace(key, reg);
    return reg;
  }

  int push_op(formula_op op, int a, int b, int code) {
    if (op == formula_op::add) {
      if (is_const_val(a, 0.0)) return b;
      if (is_const_val(b, 0.0)) return a;
      if (a > b) std::swap(a, b);
    } else if (op == formula_op::mul) {
      if (is_const_val(a, 1.0)) return b;
      if (is_const_val(b, 1.0)) return a;
      if (a > b) std::swap(a, b);
    }
    const vn_key key{static_cast<int>(ir_kind::op), static_cast<int>(op), a, b, code, 0ULL};
    const auto it = vn.find(key);
    if (it != vn.end()) return it->second;
    const int reg = static_cast<int>(ir.size());
    ir.push_back(ir_node{ir_kind::op, op, a, b, code, 0.0});
    vn.emplace(key, reg);
    return reg;
  }

  int emit(const RCP<const Basic>& e) {
    const auto it = memo.find(e);
    if (it != memo.end()) return it->second;

    int r = -1;
    if (is_evaluable_constant(e)) {
      r = push_leaf(ir_kind::constant, 0, constant_value(e));
    } else if (is_a<Symbol>(*e)) {
      const std::string nm = down_cast<const Symbol&>(*e).get_name();
      const auto pit = param_index.find(nm);
      if (pit != param_index.end()) {
        r = push_leaf(ir_kind::param, pit->second, 0.0);
      } else {
        const auto dit = data_index.find(nm);
        if (dit == data_index.end()) {
          throw std::runtime_error("internal error: unresolved symbol " + nm);
        }
        r = push_leaf(ir_kind::data, dit->second, 0.0);
      }
    } else if (is_a<Add>(*e) || is_a<Mul>(*e)) {
      const formula_op op = is_a<Add>(*e) ? formula_op::add : formula_op::mul;
      const vec_basic args = e->get_args();
      r = emit(args[0]);
      for (std::size_t q = 1; q < args.size(); ++q) {
        r = push_op(op, r, emit(args[q]), 0);
      }
    } else if (is_a<Pow>(*e)) {
      const Pow& pw = down_cast<const Pow&>(*e);
      const RCP<const Basic> base = pw.get_base();
      const RCP<const Basic> ex = pw.get_exp();
      if (eq(*base, *E)) {
        r = push_op(formula_op::exp, emit(ex), 0, 0);
      } else if (is_a<Integer>(*ex) && std::fabs(constant_value(ex)) <= std::numeric_limits<int>::max()) {
        r = push_op(formula_op::integer_power, emit(base), 0,
                    static_cast<int>(down_cast<const Integer&>(*ex).as_int()));
      } else {
        r = push_op(formula_op::power, emit(base), emit(ex), power_code(0, 0));
      }
    } else if (is_a<Log>(*e)) {
      r = push_op(formula_op::log, emit(e->get_args()[0]), 0, 0);
    } else if (is_a<Sin>(*e)) {  // of a constant in which SymEngine::cse has put a symbol
      r = push_op(formula_op::sin, emit(e->get_args()[0]), 0, 0);
    } else if (is_a<Cos>(*e)) {
      r = push_op(formula_op::cos, emit(e->get_args()[0]), 0, 0);
    } else if (const auto* pf = dynamic_cast<const prim_function*>(&*e)) {
      r = push_op(formula_op::primitive, emit(pf->get_vec()[0]), 0, primitive_code(pf->kind, pf->order));
    } else if (const auto* ef = dynamic_cast<const elem_function*>(&*e)) {
      const std::string& name = ef->get_name();
      const formula_op op = name == "log1p"   ? formula_op::log1p
                            : name == "expm1" ? formula_op::expm1
                            : name == "sin"   ? formula_op::sin
                            : name == "cos"   ? formula_op::cos
                                              : formula_op::erfc;
      r = push_op(op, emit(ef->get_vec()[0]), 0, 0);
    } else if (const auto* pwf = dynamic_cast<const power_function*>(&*e)) {
      const RCP<const Basic>& u = pwf->get_vec()[0];
      const RCP<const Basic>& ex = pwf->get_vec()[1];
      if (pwf->j == 0 && pwf->k == 0 && eq(*ex, *half)) {
        r = push_op(formula_op::sqrt, emit(u), 0, 0);
      } else {
        r = push_op(formula_op::power, emit(u), emit(ex), power_code(pwf->j, pwf->k));
      }
    } else {
      throw std::runtime_error("internal error: unsupported expression " + e->__str__());
    }

    memo[e] = r;
    return r;
  }
};

void multi_indices(int n_params, int order, int start, std::vector<int>& cur, std::vector<std::vector<int>>& out) {
  if (static_cast<int>(cur.size()) == order) {
    out.push_back(cur);
    return;
  }
  for (int k = start; k < n_params; ++k) {
    cur.push_back(k);
    multi_indices(n_params, order, k, cur, out);
    cur.pop_back();
  }
}

formula_program pack_program(const std::vector<ir_node>& ir, const std::vector<int>& out_regs,
                             const std::vector<std::pair<int, int>>& out_meta, int n_params, int n_data,
                             int max_order) {
  formula_program prog;
  prog.n_params = n_params;
  prog.n_data = n_data;
  prog.max_order = max_order;

  const int n = static_cast<int>(ir.size());
  std::vector<unsigned char> is_output(n, 0);
  std::vector<unsigned char> live(n, 0);
  for (int r : out_regs) {
    is_output[r] = 1;
    live[r] = 1;
  }
  for (int i = n - 1; i >= 0; --i) {
    if (!live[i] || ir[i].kind != ir_kind::op) continue;
    live[ir[i].a] = 1;
    if (uses_b(ir[i].op)) live[ir[i].b] = 1;
  }

  std::vector<int> reg_slot(n, -1);

  // Assign slots 0 .. nc - 1 to constants that are actually read.
  for (int i = 0; i < n; ++i) {
    if (live[i] && ir[i].kind == ir_kind::constant) {
      reg_slot[i] = static_cast<int>(prog.constants.size());
      prog.constants.push_back(ir[i].c);
    }
  }
  const int nc = static_cast<int>(prog.constants.size());

  // Assign data slots nc .. nc + n_data - 1 and parameter slots nc + n_data .. nc + n_data + n_params - 1.
  for (int i = 0; i < n; ++i) {
    if (!live[i]) continue;
    if (ir[i].kind == ir_kind::data) {
      reg_slot[i] = nc + ir[i].a;
    } else if (ir[i].kind == ir_kind::param) {
      reg_slot[i] = nc + n_data + ir[i].a;
    }
  }

  std::vector<int> last_use(n, -1);
  for (int i = n - 1; i >= 0; --i) {
    if (!live[i] || ir[i].kind != ir_kind::op) continue;
    if (last_use[ir[i].a] < 0) last_use[ir[i].a] = i;
    if (uses_b(ir[i].op) && last_use[ir[i].b] < 0) last_use[ir[i].b] = i;
  }

  int next_slot = nc + n_data + n_params;
  std::vector<int> free_slots;

  auto try_release = [&](int r, int i) {
    if (ir[r].kind == ir_kind::op && !is_output[r] && last_use[r] == i) {
      free_slots.push_back(reg_slot[r]);
    }
  };

  for (int i = 0; i < n; ++i) {
    if (!live[i] || ir[i].kind != ir_kind::op) continue;
    const ir_node& node = ir[i];
    const int ra = node.a;
    const int rb = node.b;
    const int sa = reg_slot[ra];
    const int sb = uses_b(node.op) ? reg_slot[rb] : 0;

    // Every operation reads its arguments before writing the target slot, so a dying
    // argument slot may be reused as the target of this instruction.
    try_release(ra, i);
    if (uses_b(node.op) && rb != ra) try_release(rb, i);

    int target = -1;
    if (!free_slots.empty()) {
      target = free_slots.back();
      free_slots.pop_back();
    } else {
      target = next_slot++;
    }
    reg_slot[i] = target;
    prog.instructions.push_back(formula_instruction{node.op, target, sa, sb, node.code});
  }

  prog.n_slots = next_slot;
  prog.outputs.reserve(out_regs.size());
  for (std::size_t q = 0; q < out_regs.size(); ++q) {
    prog.outputs.push_back(formula_output{out_meta[q].first, out_meta[q].second, reg_slot[out_regs[q]]});
  }
  return prog;
}

int binomial(int n, int k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  int res = 1;
  for (int i = 1; i <= k; ++i) res = res * (n - k + i) / i;
  return res;
}

int multi_index_position(int n_vars, const std::vector<int>& alpha) {
  const int m = static_cast<int>(alpha.size());
  int pos = 0;
  for (int i = 0; i < m; ++i) {
    const int prev = i == 0 ? 0 : alpha[static_cast<std::size_t>(i - 1)];
    const int rem = m - 1 - i;
    for (int c = prev; c < alpha[static_cast<std::size_t>(i)]; ++c) {
      pos += binomial((n_vars - c) + rem - 1, rem);
    }
  }
  return pos;
}

void collect_outermost_opaque(const RCP<const Basic>& e, std::set<RCP<const Basic>, RCPBasicKeyLess>& visited,
                              std::vector<RCP<const Basic>>& out) {
  if (!visited.insert(e).second) return;
  if (dynamic_cast<const opaque_function*>(&*e) != nullptr) {
    out.push_back(e);
    return;
  }
  for (const auto& arg : e->get_args()) {
    collect_outermost_opaque(arg, visited, out);
  }
}

void collect_symbols(const RCP<const Basic>& e, std::set<RCP<const Basic>, RCPBasicKeyLess>& visited,
                     std::set<std::string>& names) {
  if (!visited.insert(e).second) return;
  if (is_a<Symbol>(*e)) {
    names.insert(down_cast<const Symbol&>(*e).get_name());
    return;
  }
  for (const auto& arg : e->get_args()) {
    collect_symbols(arg, visited, names);
  }
}

formula_program compile_expression(const RCP<const Basic>& f, const std::vector<RCP<const Symbol>>& param_syms,
                                   const std::unordered_map<std::string, int>& param_index,
                                   std::unordered_map<std::string, int>& data_index, int& n_data, int max_order,
                                   int min_order,
                                   const std::function<void(vec_basic&)>& rewrite = {}) {
  const int n_params = static_cast<int>(param_syms.size());

  std::map<std::vector<int>, RCP<const Basic>> d;
  d[{}] = f;
  std::vector<std::pair<int, int>> out_meta;
  vec_basic output_exprs;

  if (min_order == 0 && !is_number_and_zero(*f)) {
    out_meta.emplace_back(0, 0);
    output_exprs.push_back(f);
  }

  for (int o = 1; o <= max_order; ++o) {
    std::vector<std::vector<int>> mi;
    std::vector<int> cur;
    multi_indices(n_params, o, 0, cur, mi);
    for (int pos_idx = 0; pos_idx < static_cast<int>(mi.size()); ++pos_idx) {
      const auto& m = mi[pos_idx];
      std::vector<int> lower(m.begin(), m.end() - 1);
      const RCP<const Basic>& prev = d[lower];
      const RCP<const Basic> deriv =
          is_number_and_zero(*prev) ? RCP<const Basic>(zero) : prev->diff(param_syms[m.back()]);
      d[m] = deriv;
      if (o >= min_order && !is_number_and_zero(*deriv)) {
        out_meta.emplace_back(o, pos_idx);
        output_exprs.push_back(deriv);
      }
    }
  }

  if (rewrite) {
    rewrite(output_exprs);
    std::vector<std::pair<int, int>> kept_meta;
    vec_basic kept_exprs;
    kept_meta.reserve(out_meta.size());
    kept_exprs.reserve(output_exprs.size());
    for (std::size_t i = 0; i < output_exprs.size(); ++i) {
      if (!is_number_and_zero(*output_exprs[i])) {
        kept_meta.push_back(out_meta[i]);
        kept_exprs.push_back(output_exprs[i]);
      }
    }
    out_meta = std::move(kept_meta);
    output_exprs = std::move(kept_exprs);
  }

  emitter em{{}, param_index, data_index, {}, {}};
  std::vector<int> out_regs;
  out_regs.reserve(output_exprs.size());

  if (!output_exprs.empty()) {
    vec_pair replacements;
    vec_basic reduced;
    SymEngine::cse(replacements, reduced, output_exprs);
    for (const auto& [sym, sub] : replacements) {
      const int reg = em.emit(sub);
      em.memo[sym] = reg;
    }
    for (const auto& ex : reduced) {
      out_regs.push_back(em.emit(ex));
    }
  }

  return pack_program(em.ir, out_regs, out_meta, n_params, n_data, max_order);
}

}  // namespace

std::vector<std::string> formula_function_names() {
  return {std::begin(function_names), std::end(function_names)};
}

formula_program compile_formula(const std::string& formula, const std::vector<std::string>& params,
                                const std::vector<std::string>& data, int max_order) {
  if (max_order < 0 || max_order > formula_max_order) {
    throw std::invalid_argument("formula: the order must be between 0 and 6");
  }

  std::unordered_map<std::string, RCP<const Basic>> declared;
  std::unordered_map<std::string, int> param_index;
  std::unordered_map<std::string, int> data_index;
  std::vector<RCP<const Symbol>> param_syms;
  param_syms.reserve(params.size());

  for (std::size_t i = 0; i < params.size(); ++i) {
    const std::string& name = params[i];
    if (declared.find(name) != declared.end()) {
      throw std::invalid_argument("formula: the name '" + name + "' is declared twice");
    }
    const std::string internal = "@p" + std::to_string(i);
    const RCP<const Symbol> sym = symbol(internal);
    declared.emplace(name, sym);
    param_index.emplace(internal, static_cast<int>(i));
    param_syms.push_back(sym);
  }

  for (std::size_t i = 0; i < data.size(); ++i) {
    const std::string& name = data[i];
    if (declared.find(name) != declared.end()) {
      throw std::invalid_argument("formula: the name '" + name + "' is declared twice");
    }
    const std::string internal = "@d" + std::to_string(i);
    const RCP<const Symbol> sym = symbol(internal);
    declared.emplace(name, sym);
    data_index.emplace(internal, static_cast<int>(i));
  }

  parser p{formula, params, data, declared};
  const RCP<const Basic> f = p.parse_all();
  int n_data = static_cast<int>(data.size());
  return compile_expression(f, param_syms, param_index, data_index, n_data, max_order, 0, {});
}

substituted_program compile_substituted(const std::vector<graph_value>& graph, int root, int n_channels,
                                        int max_order, int min_order) {
  if (max_order < 0 || max_order > formula_max_order) {
    throw std::invalid_argument("substitute: the order must be between 0 and 6");
  }
  if (min_order < 0 || min_order > max_order) {
    throw std::invalid_argument("substitute: the lowest order must be between 0 and the highest");
  }
  if (n_channels < 0) {
    throw std::invalid_argument("substitute: the number of channels must be non-negative");
  }
  const int n = static_cast<int>(graph.size());
  if (root < 0 || root >= n) {
    throw std::invalid_argument("substitute: root " + std::to_string(root) + " is outside the graph");
  }

  std::vector<int> dir_id(static_cast<std::size_t>(n), -1);
  int n_directions = 0;
  int smooth_v = -1;

  for (int v = 0; v < n; ++v) {
    const graph_value& gv = graph[static_cast<std::size_t>(v)];
    for (int in : gv.input) {
      if (in < 0 || in >= v) {
        throw std::invalid_argument("substitute: graph value " + std::to_string(v) + " has input " +
                                    std::to_string(in) + " which is not earlier");
      }
    }
    switch (gv.kind) {
      case graph_value_kind::direction:
        if (!gv.input.empty()) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) +
                                      " is a direction and must have no inputs");
        }
        dir_id[static_cast<std::size_t>(v)] = n_directions++;
        break;
      case graph_value_kind::formula:
        if (gv.params.size() != gv.input.size()) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) +
                                      " has params.size() != input.size()");
        }
        if (gv.data.size() != gv.data_column.size()) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) +
                                      " has data.size() != data_column.size()");
        }
        break;
      case graph_value_kind::library:
        if (gv.input.empty()) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) +
                                      " is a library function and must have at least one input");
        }
        break;
      case graph_value_kind::smooth:
        if (gv.input.size() != 1) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) +
                                      " is a smooth and must have exactly one input");
        }
        if (smooth_v >= 0) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) + " is a second smooth");
        }
        smooth_v = v;
        break;
    }
  }

  std::vector<unsigned char> needed(static_cast<std::size_t>(n), 0);
  needed[static_cast<std::size_t>(root)] = 1;
  for (int v = root; v >= 0; --v) {
    if (!needed[static_cast<std::size_t>(v)]) continue;
    for (int in : graph[static_cast<std::size_t>(v)].input) {
      needed[static_cast<std::size_t>(in)] = 1;
    }
  }

  substituted_program result;
  std::vector<RCP<const Symbol>> param_syms;
  std::unordered_map<std::string, int> param_index;
  std::vector<int> dir_param_idx(static_cast<std::size_t>(n), -1);

  for (int v = 0; v <= root; ++v) {
    if (needed[static_cast<std::size_t>(v)] &&
        graph[static_cast<std::size_t>(v)].kind == graph_value_kind::direction) {
      const int p_idx = static_cast<int>(result.direction.size());
      dir_param_idx[static_cast<std::size_t>(v)] = p_idx;
      result.direction.push_back(dir_id[static_cast<std::size_t>(v)]);
      const std::string internal = "@p" + std::to_string(p_idx);
      param_index.emplace(internal, p_idx);
      param_syms.push_back(symbol(internal));
    }
  }

  std::vector<RCP<const Symbol>> channel_syms;
  if (smooth_v >= 0 && needed[static_cast<std::size_t>(smooth_v)]) {
    channel_syms.reserve(static_cast<std::size_t>(n_channels));
    for (int k = 0; k < n_channels; ++k) {
      const int p_idx = static_cast<int>(result.direction.size());
      result.direction.push_back(n_directions + k);
      const std::string internal = "@p" + std::to_string(p_idx);
      param_index.emplace(internal, p_idx);
      const RCP<const Symbol> sym = symbol(internal);
      param_syms.push_back(sym);
      channel_syms.push_back(sym);
    }
  }

  std::vector<int> prelim_cols;
  std::unordered_map<int, int> col_to_prelim;
  std::vector<RCP<const Basic>> expr(static_cast<std::size_t>(n));

  for (int v = 0; v <= root; ++v) {
    if (!needed[static_cast<std::size_t>(v)]) continue;
    const graph_value& gv = graph[static_cast<std::size_t>(v)];
    switch (gv.kind) {
      case graph_value_kind::direction:
        expr[static_cast<std::size_t>(v)] = param_syms[static_cast<std::size_t>(dir_param_idx[v])];
        break;
      case graph_value_kind::formula: {
        std::unordered_map<std::string, RCP<const Basic>> declared;
        for (std::size_t i = 0; i < gv.params.size(); ++i) {
          const std::string& name = gv.params[i];
          if (declared.find(name) != declared.end()) {
            throw std::invalid_argument("substitute: graph value " + std::to_string(v) + ": the name '" + name +
                                        "' is declared twice");
          }
          declared.emplace(name, expr[static_cast<std::size_t>(gv.input[i])]);
        }
        for (std::size_t i = 0; i < gv.data.size(); ++i) {
          const std::string& name = gv.data[i];
          if (declared.find(name) != declared.end()) {
            throw std::invalid_argument("substitute: graph value " + std::to_string(v) + ": the name '" + name +
                                        "' is declared twice");
          }
          const int col = gv.data_column[i];
          auto [it, inserted] = col_to_prelim.emplace(col, static_cast<int>(prelim_cols.size()));
          if (inserted) prelim_cols.push_back(col);
          declared.emplace(name, symbol("@d" + std::to_string(it->second)));
        }
        try {
          parser p{gv.text, gv.params, gv.data, declared};
          expr[static_cast<std::size_t>(v)] = p.parse_all();
        } catch (const std::invalid_argument& e) {
          throw std::invalid_argument("substitute: graph value " + std::to_string(v) + ": " + e.what());
        }
        break;
      }
      case graph_value_kind::library: {
        vec_basic args;
        args.reserve(gv.input.size());
        for (int in : gv.input) args.push_back(expr[static_cast<std::size_t>(in)]);
        expr[static_cast<std::size_t>(v)] = make_rcp<const opaque_function>(v, std::vector<int>{}, args);
        break;
      }
      case graph_value_kind::smooth: {
        const vec_basic args{expr[static_cast<std::size_t>(gv.input[0])]};
        vec_basic terms;
        terms.reserve(static_cast<std::size_t>(n_channels) + 1);
        terms.push_back(make_rcp<const opaque_function>(v, std::vector<int>{}, args));
        for (int k = 0; k < n_channels; ++k) {
          const RCP<const Basic> hk = make_rcp<const opaque_function>(-1 - k, std::vector<int>{}, args);
          terms.push_back(mul(channel_syms[static_cast<std::size_t>(k)], hk));
        }
        expr[static_cast<std::size_t>(v)] = add(terms);
        break;
      }
    }
  }

  std::unordered_map<std::string, int> data_index;
  int n_data = 0;

  auto rewrite = [&](vec_basic& output_exprs) {
    std::set<RCP<const Basic>, RCPBasicKeyLess> visited;
    std::vector<RCP<const Basic>> opaques;
    for (const auto& ex : output_exprs) {
      collect_outermost_opaque(ex, visited, opaques);
    }

    map_basic_basic subs_map;
    std::map<std::tuple<int, int, int>, std::string> leaf_to_sym;
    int next_leaf_sym = 0;

    for (const auto& op_rcp : opaques) {
      const auto* op = dynamic_cast<const opaque_function*>(&*op_rcp);
      const int order = static_cast<int>(op->alpha.size());
      if (op->function < 0) {
        const int k = -1 - op->function;
        subs_map[op_rcp] = (order == k) ? RCP<const Basic>(one) : RCP<const Basic>(zero);
      } else {
        const int n_in = static_cast<int>(graph[static_cast<std::size_t>(op->function)].input.size());
        const int pos = multi_index_position(n_in, op->alpha);
        const auto key = std::make_tuple(op->function, order, pos);
        auto [it, inserted] = leaf_to_sym.emplace(key, std::string{});
        if (inserted) it->second = "@l" + std::to_string(next_leaf_sym++);
        subs_map[op_rcp] = symbol(it->second);
      }
    }
    for (const auto& ch : channel_syms) {
      subs_map[ch] = zero;
    }

    for (auto& ex : output_exprs) {
      ex = ex->subs(subs_map);
    }

    std::set<RCP<const Basic>, RCPBasicKeyLess> sym_visited;
    std::set<std::string> used_syms;
    for (const auto& ex : output_exprs) {
      collect_symbols(ex, sym_visited, used_syms);
    }

    for (std::size_t i = 0; i < prelim_cols.size(); ++i) {
      const std::string nm = "@d" + std::to_string(i);
      if (used_syms.count(nm) > 0) {
        const int idx = static_cast<int>(result.data_column.size());
        result.data_column.push_back(prelim_cols[i]);
        data_index.emplace(nm, idx);
      }
    }

    const int n_cols = static_cast<int>(result.data_column.size());
    for (const auto& [key, nm] : leaf_to_sym) {
      if (used_syms.count(nm) > 0) {
        const int idx = n_cols + static_cast<int>(result.leaves.size());
        result.leaves.push_back(library_leaf{std::get<0>(key), std::get<1>(key), std::get<2>(key)});
        data_index.emplace(nm, idx);
      }
    }

    n_data = static_cast<int>(result.data_column.size() + result.leaves.size());
  };

  result.program = compile_expression(expr[static_cast<std::size_t>(root)], param_syms, param_index, data_index,
                                      n_data, max_order, min_order, rewrite);
  return result;
}

}  // namespace laplace::formula
