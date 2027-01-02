// Who may use the server.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace litenpu::server {

inline std::string AsciiLower(std::string_view text) {
  std::string out(text);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

inline bool IsIpv4(std::string_view text) noexcept {
  int parts = 0;
  while (true) {
    size_t n = 0;
    int value = 0;
    while (n < text.size() && n < 4u && text[n] >= '0' && text[n] <= '9') value = value * 10 + (text[n++] - '0');
    if (n == 0u || n > 3u || value > 255) return false;
    text.remove_prefix(n);
    if (++parts == 4) return text.empty();
    if (text.empty() || text[0] != '.') return false;
    text.remove_prefix(1);
  }
}

// An address of this computer that others can't reach.
inline bool IsLoopback(std::string_view address) noexcept {
  constexpr std::string_view kMapped = "::ffff:";
  if (address.substr(0, kMapped.size()) == kMapped) address.remove_prefix(kMapped.size());
  return address == "::1" || (IsIpv4(address) && address.substr(0, 4) == "127.");
}

// The name in a Host header, in lower case and without the port and brackets.
inline std::string HostName(std::string_view host) {
  if (!host.empty() && host[0] == '[') {
    const size_t end = host.find(']');
    return end == std::string_view::npos ? std::string() : AsciiLower(host.substr(1, end - 1u));
  }
  return AsciiLower(host.substr(0, host.find(':')));
}

// The part of an origin after "://", or nothing.
inline std::string_view OriginHost(std::string_view origin) noexcept {
  const size_t at = origin.find("://");
  return at == std::string_view::npos ? std::string_view() : origin.substr(at + 3u);
}

// The headers that matter here. All are empty if the request does not have them.
struct RequestSource {
  std::string local_address;  // where the connection arrived
  std::string host;
  std::string origin;
  std::string fetch_site;  // Sec-Fetch-Site
};

// Decides whether a browser sent a request for a website that may not use the server. Such a page can't read the response,
// but the server would still do the work. Programs other than browsers don't send Origin and Sec-Fetch-Site.
class OriginPolicy {
 public:
  OriginPolicy() = default;
  // Origins such as "https://example.com", or only "*" for all websites.
  explicit OriginPolicy(const std::vector<std::string>& allowed) {
    for (const std::string& origin : allowed) allowed_.push_back(AsciiLower(origin));
  }

  bool AllowsAll() const noexcept { return std::find(allowed_.begin(), allowed_.end(), "*") != allowed_.end(); }
  bool Allows(const std::string& origin) const {
    return AllowsAll() || std::find(allowed_.begin(), allowed_.end(), AsciiLower(origin)) != allowed_.end();
  }

  // Empty if the request is fine, or else why not.
  std::string Refusal(const RequestSource& r) const {
    if (AllowsAll()) return {};
    // A website can make its own name point to this computer, and is then its own origin. But it can't use a name that
    // is always this computer, or an address.
    const std::string name = HostName(r.host);
    const bool is_address = name.find(':') != std::string::npos || IsIpv4(name);
    const bool is_local = name == "localhost" || name == "0.0.0.0" || name == "::" || IsLoopback(name);
    const bool is_listed = std::any_of(allowed_.begin(), allowed_.end(), [&](const std::string& origin) {
      return OriginHost(origin) == AsciiLower(r.host);
    });
    if (IsLoopback(r.local_address) && !is_local && !is_listed) {
      return "the host \"" + r.host + "\" may not use this server; --cors-origins can allow it";
    }
    if (!r.origin.empty()) {
      const bool same = !r.host.empty() && AsciiLower(OriginHost(r.origin)) == AsciiLower(r.host);
      if (Allows(r.origin) || (same && (is_address || is_local || is_listed))) return {};
      return "the website \"" + r.origin + "\" may not use this server; --cors-origins can allow it";
    }
    const std::string site = AsciiLower(r.fetch_site);
    if (site == "cross-site" || site == "same-site") {
      return "other websites may not use this server; --cors-origins can allow them";
    }
    return {};
  }

 private:
  std::vector<std::string> allowed_;  // in lower case
};

// Takes the same time for all wrong keys of the same length.
inline bool IsKnownKey(const std::vector<std::string>& keys, std::string_view given) noexcept {
  bool found = false;
  for (const std::string& key : keys) {
    size_t different = key.size() ^ given.size();
    for (size_t i = 0; i < given.size(); ++i) {
      const char c = key.empty() ? '\0' : key[i % key.size()];
      different |= static_cast<size_t>(static_cast<unsigned char>(c) ^ static_cast<unsigned char>(given[i]));
    }
    found = (different == 0u && !key.empty()) | found;
  }
  return found;
}

}  // namespace litenpu::server
