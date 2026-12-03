#ifndef AVX512IP_PEXT_H
#define AVX512IP_PEXT_H
//
// AVX-512 IPv4 parsing with the shape found in the integer unit.
//
// A strict dotted quad has one of 81 shapes (a, b, c, d), the digit counts of
// its four octets. The parser of avx512ip.h finds the shape from the dot mask,
// which lives in a mask register: compare, kmov, multiply-hash, load. Here the
// shape is read from the string itself with two BMI2 `pext`, in parallel with
// the vector load, so the vector side waits only for the shuffle pattern.
//
//   head = chars 0..6 (two overlapping 4-byte loads). Bit 4 of an ASCII digit
//          is 1 and that of '.' is 0, so the bit-4s of chars 1, 3, 4, 5, 6
//          (5 bits) tell a and b apart.
//   tail = 4 bytes at len-5: the bit-4s of chars len-4 and len-2 (2 bits) tell
//          d apart: "x." at len-2 means d = 1, two digits d = 2, '.' at len-4
//          and a digit at len-2 d = 3.
//   c    = len - 3 - a - b - d.
//
// `select` maps (head bits, len, tail bits) to a pattern (1152 bytes); there
// are 81 patterns plus one poison entry of 16 bytes each (1312 bytes). This
// was inspired by the AVX2 + BMI2 parser of ada pull request #1366, which uses
// pext on bit 4 of the head and tail of the string to index its shuffle table.
//
// Every entry the parser can reach -- whatever the input -- either is poison
// or places each char 0..len-1 in exactly one lane, so the per-lane range
// check after the shuffle decides validity on its own:
//   digit lanes:   0..9, or 1..9 for the lead digit of a multi-digit octet;
//   dot lanes:     exactly '.' ('.' - '0' = 0xFE after the subtraction);
//   unused lanes:  0 (the shuffle zeroes them).
// The lower bound is not stored: bit 4 of a pattern byte (ignored by pshufb)
// flags a lead digit, bit 5 a dot, and one gf2p8affineqb turns them into
// 0x01 and 0xFE. The upper bound is a constant (dots are always in lanes 7,
// 11 and 15). These properties are proven when the tables are built: a
// violation stops compilation.
//
// Like the other parsers of this repository, the masked load reads exactly
// `len` bytes; the scalar loads read chars 0..6 and len-5..len-2 (len >= 7).

#include <x86intrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ada_ip.h"  // permissive fallback for the unusual forms

namespace avx512ip_pext {

inline constexpr uint64_t bit4_mask = 0x0010101010001000;  // chars 1,3,4,5,6
inline constexpr size_t lens = 9;                          // 7..15
inline constexpr size_t row_bytes = lens * 4;              // [len - 7][tail bits]
inline constexpr size_t entries = 82;                      // entry 0 is poison

// Not constexpr: reaching it while the tables are built stops compilation.
inline void table_check_failed() noexcept {}
constexpr void table_check(bool ok) noexcept {
  if (!ok) table_check_failed();
}

struct tables_t {
  // Byte k of entry g: source char of lane k (0x80 = unused), | 0x10 if the
  // lane is the lead digit of a multi-digit octet, | 0x20 if it is a dot.
  // Dword 0 holds D, dword 3 holds A; lanes H T O dot, weights 100 10 1 0.
  alignas(64) uint8_t pattern[entries][16];
  // 2 * entry index (the pattern address is pattern + 8 * value), by head
  // bits (32), len - 7 and tail bits.
  alignas(64) uint8_t select[32 * row_bytes];
  alignas(64) uint16_t load_mask[16];
};

constexpr size_t shape_index(size_t a, size_t b, size_t c, size_t d) noexcept {
  return 1 + (a - 1) * 27 + (b - 1) * 9 + (c - 1) * 3 + (d - 1);
}

constexpr size_t pext(uint64_t word, uint64_t mask) noexcept {
  size_t index = 0, bit = 0;
  for (uint64_t m = mask; m != 0; m &= m - 1, ++bit)
    if (word & m & (~m + 1)) index |= size_t(1) << bit;
  return index;
}
constexpr uint64_t word_at(const char *s, size_t n) noexcept {
  uint64_t w = 0;
  for (size_t i = 0; i < n; ++i) w |= uint64_t(uint8_t(s[i])) << (8 * i);
  return w;
}
// The parser's index computation, on a constexpr string.
constexpr size_t head_bits(const char *s) noexcept {
  return pext(word_at(s, 4) | (word_at(s + 3, 4) << 24), bit4_mask);
}
constexpr size_t tail_bits(const char *s, size_t len) noexcept {
  return pext(word_at(s + len - 5, 4), bit4_mask);
}
// d from the tail bits (bit 0: char len-4 is a digit, bit 1: char len-2 is).
inline constexpr size_t d_of_tail[4] = {1, 1, 3, 2};

// The lower bound gf2p8affineqb computes from a pattern byte: result bit i is
// the parity of (x & matrix byte 7 - i), so bit 0 copies bit 4 and bits 1..7
// copy bit 5.
inline constexpr uint64_t bound_matrix = 0x1020202020202020ull;
constexpr uint8_t lower_bound(uint8_t x) noexcept {
  return uint8_t(((x >> 4) & 1) ? 0x01 : 0) ^ uint8_t(((x >> 5) & 1) ? 0xFE : 0);
}
constexpr uint8_t upper_bound(size_t lane) noexcept {
  return (lane % 4 == 3 && lane != 3) ? 0xFE : 9;
}

// Renders the shape with '1' for every digit.
constexpr size_t render(size_t a, size_t b, size_t c, size_t d, char *s) noexcept {
  size_t n = 0;
  const size_t digits[4] = {a, b, c, d};
  for (size_t o = 0; o < 4; ++o) {
    for (size_t i = 0; i < digits[o]; ++i) s[n++] = '1';
    if (o < 3) s[n++] = '.';
  }
  return n;
}

constexpr tables_t make_tables() noexcept {
  tables_t t{};
  // Poison: no lanes, but lane 0 is a "lead digit", so it needs >= 1 and gets
  // 0: the check always fails.
  for (size_t i = 0; i < 16; ++i) t.pattern[0][i] = 0x80;
  t.pattern[0][0] = 0x90;
  for (size_t a = 1; a <= 3; ++a)
    for (size_t b = 1; b <= 3; ++b)
      for (size_t c = 1; c <= 3; ++c)
        for (size_t d = 1; d <= 3; ++d) {
          uint8_t *e = t.pattern[shape_index(a, b, c, d)];
          for (size_t i = 0; i < 16; ++i) e[i] = 0x80;
          const size_t digits[4] = {a, b, c, d};
          size_t start = 0;
          for (size_t o = 0; o < 4; ++o) {
            const size_t g = 3 - o, k = digits[o];
            for (size_t i = 0; i < k; ++i) e[4 * g + 3 - k + i] = uint8_t(start + i);
            if (k > 1) e[4 * g + 3 - k] |= 0x10;
            if (o < 3) e[4 * g + 3] = uint8_t((start + k) | 0x20);
            start += k + 1;
          }
        }

  // Head bits -> (a, b). Two shapes with the same head bits must agree on
  // (a, b); values that no shape produces get (1, 1) (any choice is safe).
  int ab_of[32];
  for (int &x : ab_of) x = -1;
  for (size_t a = 1; a <= 3; ++a)
    for (size_t b = 1; b <= 3; ++b)
      for (size_t c = 1; c <= 3; ++c)
        for (size_t d = 1; d <= 3; ++d) {
          char s[16] = {};
          render(a, b, c, d, s);
          const size_t h = head_bits(s);
          const int ab = int((a - 1) * 3 + (b - 1));
          table_check(ab_of[h] == -1 || ab_of[h] == ab);
          ab_of[h] = ab;
        }
  for (size_t h = 0; h < 32; ++h) {
    const size_t ab = ab_of[h] < 0 ? 0 : size_t(ab_of[h]);
    const size_t a = ab / 3 + 1, b = ab % 3 + 1;
    for (size_t len = 7; len <= 15; ++len)
      for (size_t tb = 0; tb < 4; ++tb) {
        const size_t d = d_of_tail[tb];
        size_t g = 0;
        if (len >= a + b + d + 4 && len <= a + b + d + 6) g = shape_index(a, b, len - 3 - a - b - d, d);
        t.select[h * row_bytes + (len - 7) * 4 + tb] = uint8_t(2 * g);
      }
  }
  for (size_t len = 0; len < 16; ++len) t.load_mask[len] = uint16_t((1u << len) - 1);

  // Every shape reaches its own pattern through the parser's indexing.
  for (size_t a = 1; a <= 3; ++a)
    for (size_t b = 1; b <= 3; ++b)
      for (size_t c = 1; c <= 3; ++c)
        for (size_t d = 1; d <= 3; ++d) {
          char s[16] = {};
          const size_t n = render(a, b, c, d, s);
          const size_t g2 = t.select[head_bits(s) * row_bytes + (n - 7) * 4 + tail_bits(s, n)];
          table_check(g2 == 2 * shape_index(a, b, c, d));
        }

  // Every entry the parser can reach (any head bits, any tail bits, any len
  // 7..15) is poison, or covers each char 0..len-1 in exactly one lane with no
  // lane past len, dots exactly in lanes 7, 11, 15, and bounds that make the
  // range check exact.
  for (size_t h = 0; h < 32; ++h)
    for (size_t len = 7; len <= 15; ++len)
      for (size_t tb = 0; tb < 4; ++tb) {
        const size_t g2 = t.select[h * row_bytes + (len - 7) * 4 + tb];
        table_check(g2 % 2 == 0 && g2 / 2 < entries);
        const uint8_t *e = t.pattern[g2 / 2];
        if (g2 == 0) {
          table_check(lower_bound(e[0]) == 1);  // unused lane 0 holds 0 < 1
          continue;
        }
        int seen[16] = {};
        for (size_t lane = 0; lane < 16; ++lane) {
          const uint8_t x = e[lane];
          table_check((x & 0x40) == 0);
          if (x & 0x80) {
            table_check(x == 0x80);  // unused: bounds 0..9 accept the 0
            continue;
          }
          table_check((x & 0x0F) < len);
          ++seen[x & 0x0F];
          const bool dot = lane % 4 == 3;
          table_check(dot == ((x & 0x20) != 0));
          table_check(lower_bound(x) <= upper_bound(lane));
          table_check(upper_bound(lane) == (dot ? 0xFE : 9));
          table_check(lower_bound(x) == (dot ? 0xFE : (x & 0x10) ? 1 : 0));
        }
        for (size_t i = 0; i < 16; ++i) table_check(seen[i] == (i < len ? 1 : 0));
      }
  return t;
}

inline constexpr tables_t tables = make_tables();

// Vector constants, not const: GCC then uses them as memory operands instead
// of rebuilding them with mov + broadcast inside a loop.
alignas(64) inline uint8_t k_minus_zero[16] = {0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0,
                                               0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0};
alignas(16) inline uint8_t k_weights[16] = {100, 10, 1, 0, 100, 10, 1, 0,
                                            100, 10, 1, 0, 100, 10, 1, 0};
alignas(16) inline uint8_t k_high24[16] = {0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF,
                                           0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF};  // sums >= 256
alignas(16) inline uint8_t k_upper[16] = {9, 9, 9, 9, 9, 9, 9, 0xFE, 9, 9, 9, 0xFE, 9, 9, 9, 0xFE};
alignas(16) inline uint8_t k_pack[16] = {12, 8, 4, 0, 0x80, 0x80, 0x80, 0x80,
                                         0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
inline uint64_t k_matrix = bound_matrix;

#define AVX512IP_PEXT_K(x) _mm_load_si128(reinterpret_cast<const __m128i *>(x))

// Strict dotted quad, 7 <= len <= 15. Writes the address in network order.
static inline __attribute__((always_inline)) int parse_strict(const char *data, size_t len,
                                                              uint32_t *out) noexcept {
  const __m128i raw = _mm_maskz_loadu_epi8(
      _load_mask16(const_cast<__mmask16 *>(&tables.load_mask[len])), data);
  uint32_t a0, a1, b;
  std::memcpy(&a0, data, 4);
  std::memcpy(&a1, data + 3, 4);
  std::memcpy(&b, data + len - 5, 4);
  const uint64_t head = uint64_t(a0) | (uint64_t(a1) << 24);
  const size_t hb = _pext_u64(head, bit4_mask);
  const size_t tb = _pext_u64(uint64_t(b), bit4_mask);
  const size_t g2 = tables.select[hb * row_bytes + len * 4 - 7 * 4 + tb];
  const __m128i pat = _mm_load_si128(reinterpret_cast<const __m128i *>(&tables.pattern[0][0] + g2 * 8));
  const __m128i lanes = _mm_shuffle_epi8(_mm_add_epi8(raw, AVX512IP_PEXT_K(k_minus_zero)), pat);
  const __m128i sums = _mm_dpbusd_epi32(_mm_setzero_si128(), lanes, AVX512IP_PEXT_K(k_weights));
  const __m128i lb = _mm_gf2p8affine_epi64_epi8(pat, _mm_set1_epi64x(int64_t(k_matrix)), 0);
  const __mmask16 above = _mm_cmpge_epu8_mask(lanes, lb);
  const __mmask16 within = _mm_mask_cmple_epu8_mask(above, lanes, AVX512IP_PEXT_K(k_upper));
  const __mmask16 good = _mm_mask_testn_epi8_mask(within, sums, AVX512IP_PEXT_K(k_high24));
  if (!_kortestc_mask16_u8(good, good)) [[unlikely]] return 0;
  _mm_storeu_si32(out, _mm_shuffle_epi8(sums, AVX512IP_PEXT_K(k_pack)));
  return 1;
}
#undef AVX512IP_PEXT_K

}  // namespace avx512ip_pext

/**
 * Strict dotted quad only (no fallback), as needed for an IPv4 literal
 * embedded in an IPv6 address. Writes the address in network order.
 */
static inline int parse_ipv4_avx512_pext_strict(const char *input, size_t len, uint32_t *ptr) {
  if (len < 7 || len > 15) [[unlikely]] return 0;
  return avx512ip_pext::parse_strict(input, len, ptr);
}

/**
 * Same contract as parse_ipv4_avx512vl: strict dotted quad on the fast path,
 * the permissive ada parser for anything it declines (octal, hex, fewer parts,
 * a trailing dot, invalid input).
 */
static inline int parse_ipv4_avx512_pext(const char *input, size_t len, uint32_t *ptr) {
  if (len >= 7 && len <= 15 && avx512ip_pext::parse_strict(input, len, ptr)) [[likely]] return 1;
  return parse_ipv4_ada(input, len, ptr);
}

#endif
