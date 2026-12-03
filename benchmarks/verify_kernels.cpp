// verify_kernels.cpp -- exhaustive and randomized checks of the strict IPv4
// kernels (avx512ip_pext.h, avx512ip_notab11.h) and of the IPv6 direct parser
// (ipv6_direct.h).
//
//   verify_kernels [all|exhaustive|alphabet|random|ipv6]
//
// Every input is copied flush against a PROT_NONE page (end-aligned and
// start-aligned in turn), so a read outside [data, data + len) faults.
//
// IPv4: the kernels are compared with an independent strict reference (four
// decimal octets 0-255, no leading zeros) on all 2^32 addresses, on every
// short string over an adversarial alphabet, on random digit/dot strings, on
// random bytes, and on valid addresses with one byte replaced.
// IPv6: the parser is compared with inet_pton on both corpora of the benchmark
// and on two million non-canonical renderings (upper case, zero padding, any
// zero run compressed, embedded IPv4), each followed by up to two random edits.
#include <arpa/inet.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <string>

#include "avx512ip_notab11.h"
#include "avx512ip_pext.h"
#include "corpora.h"
#include "ipv6_direct.h"

static int ref_ipv4(const char *s, size_t len, uint32_t *out) {
  if (len < 7 || len > 15) return 0;
  uint32_t v = 0;
  size_t i = 0;
  for (int part = 0; part < 4; part++) {
    if (part) {
      if (i >= len || s[i] != '.') return 0;
      i++;
    }
    const size_t st = i;
    uint32_t o = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9' && i - st < 4) o = o * 10 + uint32_t(s[i++] - '0');
    const size_t n = i - st;
    if (n == 0 || n > 3 || o > 255 || (n > 1 && s[st] == '0')) return 0;
    v = v << 8 | o;
  }
  if (i != len) return 0;
  *out = __builtin_bswap32(v);
  return 1;
}

static int pext_strict(const char *s, size_t n, uint32_t *o) { return parse_ipv4_avx512_pext_strict(s, n, o); }
static int notab11_strict(const char *s, size_t n, uint32_t *o) {
  if (n < 7 || n > 15) return 0;
  return avx512ip_notab11::parse_strict(s, n, o);
}

static char *lo_edge, *hi_edge;
static uint64_t n_checked = 0, n_bad = 0;

static std::string show(const char *s, size_t len) {
  std::string r;
  for (size_t i = 0; i < len; i++) {
    const unsigned char c = (unsigned char)s[i];
    if (c >= 32 && c < 127) r += char(c);
    else r += std::format("\\x{:02x}", c);
  }
  return r;
}

static char *place(const char *s, size_t len, bool start_aligned) {
  char *p = start_aligned ? lo_edge : hi_edge - len;
  std::memcpy(p, s, len);
  return p;
}

template <int (*F)(const char *, size_t, uint32_t *)>
static void check4(const char *name, const char *s, size_t len, bool sa) {
  const char *p = place(s, len, sa);
  uint32_t want = 0, got = 0;
  const int w = ref_ipv4(s, len, &want);
  const int r = F(p, len, &got);
  n_checked++;
  if (w != r || (w && want != got))
    if (n_bad++ < 20)
      std::print("MISMATCH {} \"{}\": ref={} {:08x} parser={} {:08x}\n", name, show(s, len), w, want, r, got);
}
static void check4_all(const char *s, size_t len, bool sa) {
  check4<pext_strict>("pext", s, len, sa);
  check4<notab11_strict>("notab11", s, len, sa);
}

static void check6(const std::string &s, bool sa) {
  uint8_t want[16] = {}, got[16] = {};
  const int w = inet_pton(AF_INET6, s.c_str(), want);
  const char *p = place(s.data(), s.size(), sa);
  const int r = parse_ipv6_avx512_direct(p, s.size(), got);
  n_checked++;
  if ((w == 1) != (r == 1) || (w == 1 && std::memcmp(want, got, 16) != 0))
    if (n_bad++ < 20) std::print("MISMATCH ipv6 direct \"{}\": inet_pton={} parser={}\n", show(s.data(), s.size()), w, r);
}

static std::string render_variant(std::mt19937_64 &g) {
  uint16_t h[8];
  for (int i = 0; i < 8; i++) {
    const int k = int(g() % 10);
    h[i] = k < 4 ? 0 : k < 7 ? uint16_t(g() % 256) : uint16_t(g());
  }
  const int style = int(g() % 6);
  const bool upper = g() % 4 == 0, pad = g() % 5 == 0, v4 = g() % 4 == 0;
  const int ng = v4 ? 6 : 8;
  int zs = -1, zl = 0;  // the zero run to compress: the longest, or any
  if (style < 4) {
    for (int i = 0; i < ng;) {
      if (h[i] == 0) {
        int j = i;
        while (j < ng && h[j] == 0) j++;
        if (j - i > zl || (style == 3 && g() % 2)) {
          zs = i;
          zl = j - i;
        }
        i = j;
      } else {
        i++;
      }
    }
  }
  std::string s;
  for (int i = 0; i < ng; i++) {
    if (i == zs) {
      s += "::";
      i += zl - 1;
      continue;
    }
    if (!s.empty() && s.back() != ':') s += ':';
    s += pad ? std::format("{:04x}", h[i]) : std::format("{:x}", h[i]);
  }
  if (v4) {
    if (!s.empty() && s.back() != ':') s += ':';
    s += std::format("{}.{}.{}.{}", g() % 256, g() % 256, g() % 256, g() % 256);
  }
  if (upper)
    for (auto &c : s) c = char(std::toupper((unsigned char)c));
  return s;
}

int main(int argc, char **argv) {
  const long pg = sysconf(_SC_PAGESIZE);
  char *m = (char *)mmap(nullptr, 3 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  mprotect(m, pg, PROT_NONE);
  mprotect(m + 2 * pg, pg, PROT_NONE);
  lo_edge = m + pg;
  hi_edge = m + 2 * pg;
  const std::string phase = argc > 1 ? argv[1] : "all";
  auto want = [&](const char *p) { return phase == "all" || phase == p; };

  if (want("exhaustive")) {
    uint64_t bad = 0;
    for (uint64_t x = 0; x < (1ull << 32); x++) {
      char buf[20];
      const int n = std::snprintf(buf, sizeof buf, "%u.%u.%u.%u", unsigned(x >> 24), unsigned(x >> 16 & 255),
                                  unsigned(x >> 8 & 255), unsigned(x & 255));
      const char *p = place(buf, size_t(n), x & 1);
      const uint32_t expect = __builtin_bswap32(uint32_t(x));
      uint32_t got = 0;
      if (!pext_strict(p, size_t(n), &got) || got != expect)
        if (bad++ < 10) std::print("EXHAUSTIVE FAIL pext {}\n", buf);
      if (!notab11_strict(p, size_t(n), &got) || got != expect)
        if (bad++ < 10) std::print("EXHAUSTIVE FAIL notab11 {}\n", buf);
    }
    std::print("{}  exhaustive: all 2^32 addresses, {} failures\n", bad ? "FAIL" : "ok  ", bad);
    n_bad += bad;
  }

  if (want("alphabet")) {
    // '/' and ':' border the digits; 0x1E and 0x3E share bit 4 with digits or
    // flip it; 0xAE and 0xB1 are '.' and '1' with bit 7 set; NUL.
    const char alpha[] = {'0', '1', '2', '5', '9', '.', '/', ':', '\x00', '\xae', '\xb1', '\x1e'};
    const int A = sizeof alpha;
    char s[32];
    for (size_t len = 0; len <= 17; len++) {
      uint64_t total = 1;
      for (size_t i = 0; i < len; i++) total *= A;
      if (total <= 40000000ull) {
        for (uint64_t idx = 0; idx < total; idx++) {
          uint64_t t = idx;
          for (size_t i = 0; i < len; i++) {
            s[i] = alpha[t % A];
            t /= A;
          }
          check4_all(s, len, idx & 1);
        }
      } else {
        std::mt19937_64 g(len);
        for (uint64_t it = 0; it < 30000000ull; it++) {
          uint64_t t = g();
          for (size_t i = 0; i < len; i++) {
            s[i] = alpha[t % A];
            t /= A;
            if (i % 16 == 15) t = g();
          }
          check4_all(s, len, it & 1);
        }
      }
    }
    const char dd[] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.'};
    std::mt19937_64 g(99);
    for (size_t len = 6; len <= 17; len++)
      for (uint64_t it = 0; it < 20000000ull; it++) {
        uint64_t t = g();
        for (size_t i = 0; i < len; i++) {
          s[i] = dd[t % 11];
          t /= 11;
          if (i % 16 == 15) t = g();
        }
        check4_all(s, len, it & 1);
      }
    std::print("{}  alphabet and digit/dot strings: {} checks so far, {} mismatches\n", n_bad ? "FAIL" : "ok  ",
               n_checked, n_bad);
  }

  if (want("random")) {
    std::mt19937_64 g(7);
    char s[32];
    for (uint64_t it = 0; it < 100000000ull; it++) {
      const size_t len = 6 + g() % 12;
      const uint64_t t = g(), u = g();
      for (size_t i = 0; i < len; i++) s[i] = char(i < 8 ? t >> (8 * i) : u >> (8 * (i - 8)));
      check4_all(s, len, it & 1);
    }
    for (uint64_t it = 0; it < 100000000ull; it++) {
      const uint32_t x = uint32_t(g());
      const int n = std::snprintf(s, sizeof s, "%u.%u.%u.%u", x >> 24, x >> 16 & 255, x >> 8 & 255, x & 255);
      const uint64_t t = g();
      s[t % unsigned(n)] = char(t >> 8);
      check4_all(s, size_t(n), it & 1);
    }
    std::print("{}  random: {} checks so far, {} mismatches\n", n_bad ? "FAIL" : "ok  ", n_checked, n_bad);
  }

  if (want("ipv6")) {
    const uint64_t before = n_checked;
    bool sa = false;
    for (const auto &s : generate_realistic_ipv6_addresses(100000)) check6(s, sa = !sa);
    for (const auto &s : generate_random_ipv6_addresses(100000)) check6(s, sa = !sa);
    static const char alpha[] = ":.0123456789abcdefABCDEFgxG /%\x80\xba";
    std::mt19937_64 g(2024);
    for (int it = 0; it < 2000000; it++) {
      std::string s = render_variant(g);
      check6(s, sa = !sa);
      const int edits = int(g() % 3);
      for (int e = 0; e < edits && !s.empty(); e++) {
        const size_t p = g() % s.size();
        const int op = int(g() % 3);
        const char c = alpha[g() % (sizeof alpha - 1)];
        if (op == 0) s[p] = c;
        else if (op == 1) s.insert(s.begin() + long(p), c);
        else s.erase(p, 1);
      }
      if (edits) check6(s, sa = !sa);
    }
    std::print("{}  ipv6: {} checks against inet_pton, {} mismatches so far\n", n_bad ? "FAIL" : "ok  ",
               n_checked - before, n_bad);
  }
  return n_bad ? 1 : 0;
}
