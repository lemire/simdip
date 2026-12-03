#ifndef AVX512IP_NOTAB11_H
#define AVX512IP_NOTAB11_H
//
// Table-free AVX-512 IPv4 parsing (VBMI2 + VNNI): the shuffle pattern is
// computed from the positions of the dots, not looked up.
//
// Layout: one octet per dword, dword 0 = D ... dword 3 = A; lanes per dword
// H T O x (hundreds, tens, ones, spare), weights 100 10 1 0, so one vpdpbusd
// yields the four octets.
//
//   The load fills lanes >= len with '.', and one compare masked to lanes
//   0..len gives M = the dots plus a terminator at len.
//   c = compress(M, 1..16) = [d1+1, d2+1, d3+1, len+1, 0, ...] when there are
//   exactly three dots. Octet j ends at E1 - 1 (E1 = c[...]) and starts at S.
//   av = per dword (E1-4, E1-3, E1-2, S): the source lane of H, T, O, and S.
//   bv = per dword (S, S, S, E1-4).
//   kv = av >= bv (signed): H, T, O lanes are inside the octet; the spare lane
//   says the octet has at most 3 digits. Where kv is clear, the lane takes a
//   fill value instead: 0 for H and T (they are optional), 0xFF for O and the
//   spare lane (so an empty or a 4-digit octet fails the <= 9 test).
//   A fourth dot moves A's start (c[4]) past its end; fewer than three dots
//   leave an end at 0: either way an octet fails.
//   Leading zero: the lane at index S of a 2- or 3-digit octet must be >= 1.
//   Overflow: (sums << 4) is or-ed into bytes 1..3 of each dword, so an octet
//   > 255 puts a byte >= 0x10 there and fails the same <= 9 test.
//
// Only the input [data, data + len) and register constants are read. The
// masks are built with kmovd. Compared with parse_ipv4_avx512vl_notab5 it has
// fewer instructions on Intel's port 5 (no kor, no separate overflow compare).

#include <x86intrin.h>

#include <cstddef>
#include <cstdint>

#include "ada_ip.h"  // permissive fallback for the unusual forms

namespace avx512ip_notab11 {

alignas(64) inline uint8_t k[12][16] = {
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},  // 0 compress source
    {3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 4},          // 1 av pattern
    {0xFC, 0xFD, 0xFE, 0, 0xFC, 0xFD, 0xFE, 0, 0xFC, 0xFD, 0xFE, 0, 0xFC, 0xFD, 0xFE, 0},  // 2 av offsets
    {3, 3, 3, 0, 7, 7, 7, 4, 11, 11, 11, 8, 15, 15, 15, 12},  // 3 bv from av
    {0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF},  // 4 fill
    {'.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.'},  // 5 dots
    {0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0,
     0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0},          // 6 -'0'
    {100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0},  // 7 weights
    {1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0},          // 8 lead-digit bound
    {9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9},          // 9 upper bound
    {0, 0xF0, 0xFF, 0xFF, 0, 0xF0, 0xFF, 0xFF, 0, 0xF0, 0xFF, 0xFF, 0, 0xF0, 0xFF, 0xFF},  // 10 overflow bytes << 4
    {12, 8, 4, 0, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},  // 11 pack A B C D
};

#define AVX512IP_NOTAB11_K(i) _mm_load_si128(reinterpret_cast<const __m128i *>(k[i]))
// Strict dotted quad, 7 <= len <= 15. Writes the address in network order.
static inline __attribute__((always_inline)) int parse_strict(const char *data, size_t len,
                                                              uint32_t *out) noexcept {
  const uint32_t kmi = _bzhi_u32(0xFFFF, uint32_t(len));
  const __m128i dots = AVX512IP_NOTAB11_K(5);
  const __m128i raw = _mm_mask_loadu_epi8(dots, _cvtu32_mask16(kmi), data);
  const __mmask16 m = _mm_mask_cmpeq_epi8_mask(_cvtu32_mask16(2 * kmi + 1), raw, dots);
  const __m128i c = _mm_maskz_compress_epi8(m, AVX512IP_NOTAB11_K(0));
  const __m128i av = _mm_add_epi8(_mm_shuffle_epi8(c, AVX512IP_NOTAB11_K(1)), AVX512IP_NOTAB11_K(2));
  const __m128i bv = _mm_shuffle_epi8(av, AVX512IP_NOTAB11_K(3));
  const __mmask16 kv = _mm_cmpge_epi8_mask(av, bv);
  const __m128i lanes = _mm_mask_shuffle_epi8(AVX512IP_NOTAB11_K(4), kv,
                                              _mm_add_epi8(raw, AVX512IP_NOTAB11_K(6)), av);
  const __m128i sums = _mm_dpbusd_epi32(_mm_setzero_si128(), lanes, AVX512IP_NOTAB11_K(7));
  const __m128i lb = _mm_and_si128(_mm_cmpeq_epi8(av, bv), AVX512IP_NOTAB11_K(8));
  const __m128i chk =
      _mm_ternarylogic_epi32(lanes, _mm_slli_epi16(sums, 4), AVX512IP_NOTAB11_K(10), 0xF8);
  const __mmask16 above = _mm_cmpge_epu8_mask(lanes, lb);
  const __mmask16 good = _mm_mask_cmple_epu8_mask(above, chk, AVX512IP_NOTAB11_K(9));
  if (!_kortestc_mask16_u8(good, good)) [[unlikely]] return 0;
  _mm_storeu_si32(out, _mm_shuffle_epi8(sums, AVX512IP_NOTAB11_K(11)));
  return 1;
}
#undef AVX512IP_NOTAB11_K

}  // namespace avx512ip_notab11

/**
 * Same contract as parse_ipv4_avx512vl: strict dotted quad on the fast path,
 * the permissive ada parser for anything it declines.
 */
static inline int parse_ipv4_avx512_notab11(const char *input, size_t len, uint32_t *ptr) {
  if (len >= 7 && len <= 15 && avx512ip_notab11::parse_strict(input, len, ptr)) [[likely]] return 1;
  return parse_ipv4_ada(input, len, ptr);
}

#endif
