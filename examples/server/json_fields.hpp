// What the parts of the HTTP API share to read and write JSON.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "llm/json.hpp"
#include "server/api.hpp"
#include "server/text_stream.hpp"

namespace litenpu::server {

using llm::Json;

inline Json Int(int64_t value) {
  Json j;
  j.type = Json::Type::Int;
  j.integer = value;
  return j;
}

inline Json Number(double value) {
  Json j;
  j.type = Json::Type::Float;
  j.number = value;
  return j;
}

inline Json Array() {
  Json j;
  j.type = Json::Type::Array;
  return j;
}

inline int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

[[noreturn]] inline void Refuse(const std::string& message) { throw ApiError{400, message}; }

inline Json Parse(const std::string& body) {
  Json j;
  std::string error;
  if (!IsValidUtf8(body)) Refuse("the body is not valid UTF-8");
  if (!llm::ParseJson(body, j, error)) Refuse(error);
  if (!j.IsObject()) Refuse("the body has to be a JSON object");
  return j;
}

// A field that is not null, or null.
inline const Json* Field(const Json& j, const char* name) {
  const Json* value = j.Find(name);
  return value == nullptr || value->type == Json::Type::Null ? nullptr : value;
}

inline void Read(const Json& j, const char* name, bool& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  if (v->type != Json::Type::Bool) Refuse(std::string(name) + " has to be true or false");
  out = v->boolean;
}

inline void Read(const Json& j, const char* name, float& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  const double number = v->type == Json::Type::Int ? static_cast<double>(v->integer) : v->number;
  if ((v->type != Json::Type::Int && v->type != Json::Type::Float) ||
      !(std::fabs(number) <= double{std::numeric_limits<float>::max()})) {
    Refuse(std::string(name) + " has to be a number");
  }
  out = static_cast<float>(number);
}

inline int64_t ReadInt(const Json& v, const char* name) {
  // Some clients write all numbers with a decimal point.
  if (v.type == Json::Type::Float && v.number == std::floor(v.number) && std::fabs(v.number) < 9e15) {
    return static_cast<int64_t>(v.number);
  }
  if (v.type != Json::Type::Int) Refuse(std::string(name) + " has to be a whole number");
  return v.integer;
}

inline void Read(const Json& j, const char* name, uint32_t& out) {
  const Json* v = Field(j, name);
  if (v == nullptr) return;
  const int64_t value = ReadInt(*v, name);
  if (value < 0 || value > std::numeric_limits<int32_t>::max()) Refuse(std::string(name) + " is out of range");
  out = static_cast<uint32_t>(value);
}

inline std::vector<std::string> ReadStrings(const Json& v, const char* name) {
  std::vector<std::string> out;
  if (v.IsString()) return {v.string};
  const std::string message = std::string(name) + " has to be a string or a list of strings";
  if (!v.IsArray()) Refuse(message);
  for (const Json& item : v.array) {
    if (!item.IsString()) Refuse(message);
    out.push_back(item.string);
  }
  return out;
}

// For fields that are known but can't be used. Values that change nothing are fine.
inline void RefuseFields(const Json& j, std::initializer_list<const char*> names) {
  for (const char* name : names) {
    const Json* v = Field(j, name);
    if (v == nullptr || (v->type == Json::Type::Bool && !v->boolean) || (v->type == Json::Type::Int && v->integer == 0) ||
        (v->IsString() && v->string.empty()) || (v->IsArray() && v->array.empty())) {
      continue;
    }
    Refuse(std::string(name) + " is not supported here");
  }
}

[[noreturn]] inline void RefuseGrammar(xpcom::Result hr, const std::string& error) {
  if (hr == xpcom::Result::ErrOutOfMemory) throw std::bad_alloc();
  if (hr != xpcom::Result::ErrInvalidArg) throw ApiError{500, std::string("cannot create the grammar: ") + xpcom::ResultToString(hr)};
  Refuse(error);
}

// Such as "cmpl-9aZ".
inline std::string RandomId(const char* prefix) {
  std::random_device random;
  std::string id = prefix;
  for (int i = 0; i < 24; ++i) id += "0123456789abcdef"[random() % 16u];
  return id;
}

inline const char* FinishName(FinishReason reason) { return reason == FinishReason::Stop ? "stop" : "length"; }

inline std::string Event(const Json& j) { return "data: " + llm::JsonToString(j) + "\n\n"; }

}  // namespace litenpu::server
