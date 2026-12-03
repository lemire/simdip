// appendix_check.cpp -- the code listings of the paper's Appendix A, compiled
// as printed, checked against the shipped kernels.
//
// ipv4_table_body.inc is the listing of the table-driven kernel without its
// first six lines (the declaration of the compile-time tables, which here come
// from avx512ip_pext.h); ipv4_tablefree.inc and ipv6.inc are the other two
// listings, verbatim. Each listing is compiled in its own namespace and must
// return exactly what the shipped kernel returns, value and output bytes.
//
//   appendix_check ipv4 <shard> <shards>   all 2^32 dotted quads, one shard
//   appendix_check ipv4rand                150 million random and mutated strings
//   appendix_check ipv6                    4.4 million IPv6 strings
#include <cstring>
#include <cstdio>
#include <format>
#include <random>
#include <string>
#include "avx512ip_notab11.h"
#include "avx512ip_pext.h"
#include "ipv6_direct.h"
#include "corpora.h"

namespace L1 { using avx512ip_pext::tables;
#include "ipv4_table_body.inc"
}
namespace L2 {
#include "ipv4_tablefree.inc"
}
namespace L3 {
using L1::parse_ipv4_avx512_pext_strict;  // the printed strict kernel
using vtlmks_opt::k::hex_lo; using vtlmks_opt::k::hex_hi; using vtlmks_opt::k::iota64;
using vtlmks_opt::gather_store; using vtlmks::parse_ipv6_scalar;
uint8_t lane0_minus1[16] = {0xFF};
uint8_t wmax8[16] = {3, 3, 3, 3, 3, 3, 3, 3, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
uint8_t iota16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
char colons[64];
__m128i load(const void *p) { return _mm_loadu_si128((const __m128i *)p); }
__m512i load512(const void *p) { return _mm512_loadu_si512(p); }
#include "ipv6.inc"
}

static uint64_t bad = 0, n = 0;
static void c4(const char *s, size_t len) {
  uint32_t a = 0, b = 0, c = 0;
  int ra = parse_ipv4_avx512_pext(s, len, &a), rb = L1::parse_ipv4_avx512_pext(s, len, &b);
  int rc = L2::parse_ipv4_avx512_notab11(s, len, &c);
  uint32_t d = 0, e = 0;
  int rd = parse_ipv4_avx512_pext_strict(s, len, &d), re = L1::parse_ipv4_avx512_pext_strict(s, len, &e);
  n++;
  if (ra != rb || ra != rc || (ra && (a != b || a != c)) || rd != re || (rd && d != e))
    if (bad++ < 10) std::printf("IPV4 \"%.*s\" %d %08x | %d %08x | %d %08x\n", int(len), s, ra, a, rb, b, rc, c);
}
static void c6(const std::string &s) {
  uint8_t a[16] = {}, b[16] = {};
  int ra = parse_ipv6_avx512_direct(s.data(), s.size(), a), rb = L3::parse_ipv6_avx512_direct(s.data(), s.size(), b);
  n++;
  if (ra != rb || (ra && std::memcmp(a, b, 16)))
    if (bad++ < 10) std::printf("IPV6 \"%s\" %d %d\n", s.c_str(), ra, rb);
}
static std::string variant(std::mt19937_64 &g) {
  uint16_t h[8];
  for (int i = 0; i < 8; i++) { int k = int(g() % 10); h[i] = k < 4 ? 0 : k < 7 ? uint16_t(g() % 256) : uint16_t(g()); }
  bool v4 = g() % 4 == 0; int ng = v4 ? 6 : 8, zs = -1, zl = 0;
  for (int i = 0; i < ng;) { if (h[i] == 0) { int j = i; while (j < ng && h[j] == 0) j++; if (j - i > zl || g() % 3 == 0) { zs = i; zl = j - i; } i = j; } else i++; }
  std::string s;
  for (int i = 0; i < ng; i++) { if (i == zs) { s += "::"; i += zl - 1; continue; } if (!s.empty() && s.back() != ':') s += ':'; s += std::format("{:x}", h[i]); }
  if (v4) { if (!s.empty() && s.back() != ':') s += ':'; s += std::format("{}.{}.{}.{}", g() % 256, g() % 256, g() % 256, g() % 256); }
  return s;
}
int main(int argc, char **argv) {
  if (argc < 2 || (std::string(argv[1]) == "ipv4" && argc < 4)) {
    std::printf("usage: %s ipv4 <shard> <shards> | ipv4rand | ipv6\n", argv[0]);
    return 1;
  }
  std::memset(L3::colons, ':', 64);
  std::string mode = argv[1];
  if (mode == "ipv4") {
    uint64_t shard = std::stoull(argv[2]), ns = std::stoull(argv[3]); char buf[24];
    for (uint64_t x = shard; x < (1ull << 32); x += ns) {
      int len = std::snprintf(buf, sizeof buf, "%u.%u.%u.%u", unsigned(x >> 24), unsigned(x >> 16 & 255), unsigned(x >> 8 & 255), unsigned(x & 255));
      c4(buf, size_t(len));
    }
  } else if (mode == "ipv4rand") {
    std::mt19937_64 g(5); char s[32]; const char al[] = "0123456789..../:\x00\xae\xb1\x1e";
    for (uint64_t it = 0; it < 100000000ull; it++) { size_t len = 1 + g() % 17; uint64_t t = g(); for (size_t i = 0; i < len; i++) { s[i] = al[t % 21]; t /= 21; if (i % 12 == 11) t = g(); } c4(s, len); }
    for (uint64_t it = 0; it < 50000000ull; it++) { uint32_t x = uint32_t(g()); int k = std::snprintf(s, sizeof s, "%u.%u.%u.%u", x >> 24, x >> 16 & 255, x >> 8 & 255, x & 255); uint64_t t = g(); s[t % unsigned(k)] = char(t >> 8); c4(s, size_t(k)); }
  } else {
    for (auto &s : generate_realistic_ipv6_addresses(200000)) c6(s);
    for (auto &s : generate_random_ipv6_addresses(200000)) c6(s);
    std::mt19937_64 g(9); const char al[] = ":.0123456789abcdefABCDEFgx /%\x80";
    for (int it = 0; it < 2000000; it++) {
      std::string s = variant(g); c6(s);
      for (int e = int(g() % 3); e > 0 && !s.empty(); e--) { size_t p = g() % s.size(); int op = int(g() % 3); char c = al[g() % (sizeof al - 1)]; if (op == 0) s[p] = c; else if (op == 1) s.insert(s.begin() + long(p), c); else s.erase(p, 1); }
      c6(s);
    }
  }
  std::printf("%s %s: %llu checks, %llu mismatches\n", bad ? "FAIL" : "ok  ", mode.c_str(), (unsigned long long)n, (unsigned long long)bad);
  return bad != 0;
}
