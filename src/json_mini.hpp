#pragma once
// =============================================================================
// json_mini.hpp: a small, strict JSON reader for the structure file (docs/structure_file.md). Host only.
//
// Strict on purpose: no comments, no trailing commas, no duplicate keys, no NaN / Infinity, UTF-8 passed through as
// bytes. Numbers keep their text and are converted with strtod, so "40.0" in a file gives exactly the double that
// atof("40.0") gives on the command line (both are correctly rounded): a structure written from today's flags can be
// bit-identical to them. Every error names the line and column.
// =============================================================================

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fdtd {
namespace json {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;                      // String: the text; Number: the literal as written
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value> > obj;   // in file order
    int line = 0, col = 0;                // where the value starts (1-based)

    const Value* get(const std::string& k) const {
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const char* kind_name() const {
        switch (kind) { case Null: return "null"; case Bool: return "boolean"; case Number: return "number";
                        case String: return "string"; case Array: return "array"; default: return "object"; }
    }
};

class Parser {
public:
    Parser(const std::string& text) : s_(text) {}
    bool parse(Value& out, std::string& err) {
        out = Value();
        skip_ws();
        if (!value(out, err)) return false;
        skip_ws();
        if (p_ != s_.size()) { err = where() + "unexpected text after the top-level value"; return false; }
        return true;
    }
private:
    const std::string& s_;
    size_t p_ = 0;
    int line_ = 1, col_ = 1;

    std::string where() const { return "line " + std::to_string(line_) + ", column " + std::to_string(col_) + ": "; }
    void adv() { if (s_[p_] == '\n') { ++line_; col_ = 1; } else ++col_; ++p_; }
    void skip_ws() { while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) adv(); }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (s_.compare(p_, n, w) != 0) return false;
        for (size_t i = 0; i < n; ++i) adv();
        return true;
    }
    bool value(Value& v, std::string& err) {
        if (p_ >= s_.size()) { err = where() + "unexpected end of file"; return false; }
        v.line = line_; v.col = col_;
        const char ch = s_[p_];
        if (ch == '{') return object(v, err);
        if (ch == '[') return array(v, err);
        if (ch == '"') { v.kind = Value::String; return string(v.str, err); }
        if (ch == 't') { if (lit("true"))  { v.kind = Value::Bool; v.b = true;  return true; } }
        else if (ch == 'f') { if (lit("false")) { v.kind = Value::Bool; v.b = false; return true; } }
        else if (ch == 'n') { if (lit("null"))  { v.kind = Value::Null; return true; } }
        else if (ch == '-' || (ch >= '0' && ch <= '9')) return number(v, err);
        err = where() + "unexpected character '" + std::string(1, ch) + "'";
        return false;
    }
    bool number(Value& v, std::string& err) {
        const size_t a = p_;
        auto digits = [&]() { size_t n = 0; while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') { adv(); ++n; } return n; };
        if (s_[p_] == '-') adv();
        if (p_ < s_.size() && s_[p_] == '0') adv();
        else if (digits() == 0) { err = where() + "a number needs digits"; return false; }
        if (p_ < s_.size() && s_[p_] == '.') { adv(); if (digits() == 0) { err = where() + "digits expected after '.'"; return false; } }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            adv(); if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) adv();
            if (digits() == 0) { err = where() + "digits expected in the exponent"; return false; }
        }
        v.kind = Value::Number; v.str = s_.substr(a, p_ - a); v.num = std::strtod(v.str.c_str(), nullptr);
        return true;
    }
    bool string(std::string& out, std::string& err) {
        adv();   // opening quote
        out.clear();
        while (p_ < s_.size()) {
            const char ch = s_[p_];
            if (ch == '"') { adv(); return true; }
            if ((unsigned char)ch < 0x20) { err = where() + "control character in a string"; return false; }
            if (ch == '\\') {
                adv(); if (p_ >= s_.size()) break;
                const char e = s_[p_];
                switch (e) {
                    case '"': out += '"'; break; case '\\': out += '\\'; break; case '/': out += '/'; break;
                    case 'b': out += '\b'; break; case 'f': out += '\f'; break; case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break; case 't': out += '\t'; break;
                    default: err = where() + "unsupported escape \\" + std::string(1, e) + " (\\u is not accepted)"; return false;
                }
                adv(); continue;
            }
            out += ch; adv();
        }
        err = where() + "unterminated string"; return false;
    }
    bool array(Value& v, std::string& err) {
        v.kind = Value::Array; adv(); skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') { adv(); return true; }
        for (;;) {
            Value e; skip_ws(); if (!value(e, err)) return false; v.arr.push_back(std::move(e)); skip_ws();
            if (p_ >= s_.size()) { err = where() + "unterminated array"; return false; }
            if (s_[p_] == ',') { adv(); skip_ws(); if (p_ < s_.size() && s_[p_] == ']') { err = where() + "trailing comma"; return false; } continue; }
            if (s_[p_] == ']') { adv(); return true; }
            err = where() + "',' or ']' expected"; return false;
        }
    }
    bool object(Value& v, std::string& err) {
        v.kind = Value::Object; adv(); skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') { adv(); return true; }
        for (;;) {
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != '"') { err = where() + "a key (string) expected"; return false; }
            std::string k; if (!string(k, err)) return false;
            for (const auto& kv : v.obj) if (kv.first == k) { err = where() + "duplicate key \"" + k + "\""; return false; }
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') { err = where() + "':' expected"; return false; }
            adv(); skip_ws();
            Value e; if (!value(e, err)) return false; v.obj.emplace_back(k, std::move(e)); skip_ws();
            if (p_ >= s_.size()) { err = where() + "unterminated object"; return false; }
            if (s_[p_] == ',') { adv(); skip_ws(); if (p_ < s_.size() && s_[p_] == '}') { err = where() + "trailing comma"; return false; } continue; }
            if (s_[p_] == '}') { adv(); return true; }
            err = where() + "',' or '}' expected"; return false;
        }
    }
};

inline bool parse(const std::string& text, Value& out, std::string& err) { Parser p(text); return p.parse(out, err); }

}  // namespace json
}  // namespace fdtd
