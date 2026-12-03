#ifndef IPV6_DIRECT_H
#define IPV6_DIRECT_H
//
// AVX-512 IPv6 parsing with direct placement of the "::" fields.
//
// A derivative of vtlmks_opt::parse_ipv6_avx512_opt (vtlmks_ipv6_opt.h, after
// Peter Fors's parser). Same contract: returns 1 and writes the 16 bytes in
// network order for a valid address, 0 otherwise; `out` may be written even
// when 0 is returned. Three changes:
//
//  1. The "::" arm places its fields without compress/expand. With the colon
//     offsets comp = [q0, q1, ...] (terminator and fill colons after the C
//     colons of the address) and `head` = the number of groups before the
//     "::", output slot j takes
//        field j                 if j < head,
//        field C - 7 + j         if that is >= head (counted from the end),
//        an inserted zero group  otherwise (end = prev = -1).
//     One add, two compares, a blend and two masked pshufb replace two
//     vpcompressb and two vpexpandb (each 2 uops on port 5 on Intel). The
//     group count is n = C - ("::" at the start) - ("::" at the end), which
//     must be at most 7.
//  2. The clean eight-group arm (no "::") is the optimized parser's, verbatim.
//  3. Embedded IPv4 ("X:d.d.d.d") is handled in the register: once the SIMD
//     arms decline and a dot is found, lanes from the quad on become
//     "0:0" + colon fill, the result is parsed once as "X:0:0", and the four
//     bytes of the quad, parsed by the strict IPv4 kernel, are patched in.
//     No buffer round trip and no scalar reparse.
//
// Lengths outside [2, 45] and embedded-IPv4 strings the SIMD path cannot settle
// go to the scalar reference parser. A dot-free string that the core rejects
// is reported invalid directly (a second "::", a zone identifier, an over-long
// group, a stray character): this relies on the core never rejecting a valid
// dot-free address, which verify_kernels checks against inet_pton. The
// accepted language is that of vtlmks::parse_ipv6_scalar (inet_pton's).

#include "avx512ip_pext.h"
#include "vtlmks_ipv6_opt.h"

namespace ipv6_direct {
namespace k = vtlmks_opt::k;

alignas(16) static const int8_t iota16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
// Not const: GCC then keeps it as a memory operand instead of rebuilding the
// broadcast (mov + vpbroadcastd) on every iteration of a calling loop.
alignas(64) inline char k_colons[65] = "::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::";
static inline __m512i colons() { return _mm512_load_si512(k_colons); }

// Both SIMD arms on a vector already loaded (lanes >= len hold ':').
// 2 <= len <= 45.
__attribute__((always_inline)) static inline int body(__m512i v, size_t len, uint8_t *out) {
  const __mmask64 active = (__mmask64)_bzhi_u64(~0ull, (uint32_t)len);
  const __mmask64 mcolon = _mm512_cmpeq_epi8_mask(v, colons());
  const __m512i nib =
      _mm512_permutex2var_epi8(_mm512_load_si512(k::hex_lo), v, _mm512_load_si512(k::hex_hi));
  const __m512i comp = _mm512_maskz_compress_epi8(mcolon, _mm512_load_si512(k::iota64));
  const __m128i comp128 = _mm512_castsi512_si128(comp);
  const uint64_t mc = (uint64_t)mcolon;
  const uint64_t act = (uint64_t)active;
  const uint64_t dc = mc & (mc >> 1) & (act >> 1);  // "::" (first colon of the pair)
  const __m128i prev_full = _mm_or_si128(_mm_bslli_si128(comp128, 1), k::lane0ff);
  const __m128i w1 = _mm_sub_epi8(comp128, prev_full);  // group width + 1
  if (!dc) {  // eight groups
    vtlmks_opt::gather_store(comp128, prev_full, nib, out);
    const __m512i fused = _mm512_ternarylogic_epi32(nib, v, k::hi_bit, 0xf8);
    __mmask64 kerr = _kandn_mask64(mcolon, _mm512_movepi8_mask(fused));
    kerr = _kor_mask64(kerr, (__mmask64)(uint16_t)_mm_cmpgt_epu8_mask(_mm_sub_epi8(w1, k::two), k::wmax8));
    const uint64_t bad = (uint64_t)(_mm_popcnt_u64(mc & act) != 7) | (uint64_t)kerr;
    return bad ? 0 : 1;
  }
  // "::": direct placement.
  const uint32_t C = (uint32_t)_mm_popcnt_u64(mc & act);
  const uint32_t head = (uint32_t)_mm_popcnt_u64(mc & (dc - 1)) + (uint32_t)(dc > 1);
  const __m128i j = _mm_load_si128(reinterpret_cast<const __m128i *>(iota16));
  const __m128i hb = _mm_set1_epi8((char)head);
  const __m128i t = _mm_add_epi8(j, _mm_set1_epi8((char)(C - 7)));
  const __mmask16 use_head = _mm_cmpgt_epi8_mask(hb, j);
  const __mmask16 use_tail = _mm_cmpge_epi8_mask(t, hb);
  const __m128i idx = _mm_mask_mov_epi8(t, use_head, j);
  const __mmask16 real = _kor_mask16(use_head, use_tail);
  const __m128i ends8 = _mm_mask_shuffle_epi8(k::minus1, real, comp128, idx);
  const __m128i prev8 = _mm_mask_shuffle_epi8(k::minus1, real, prev_full, idx);
  vtlmks_opt::gather_store(ends8, prev8, nib, out);
  uint64_t bad = _mm512_movepi8_mask(v);    // high-bit bytes
  bad |= _mm512_movepi8_mask(nib) & ~mc;    // non-hex
  bad |= _blsr_u64(dc);                     // more than one "::"
  // groups written: C colons, minus one for a "::" at either end
  const uint32_t n = C - (uint32_t)(dc & 1) - (uint32_t)((dc >> (len - 2)) & 1);
  bad |= (uint64_t)(n > 7);
  bad |= _mm_cmpgt_epu8_mask(w1, k::five);  // a group longer than 4
  bad |= (mc & 1ull) & ~dc;                 // stray leading colon
  bad |= ((mc >> (len - 1)) & 1ull) & ~(dc >> (len - 2));  // stray trailing colon
  return bad ? 0 : 1;
}

// Embedded IPv4: "X:d.d.d.d" has the group layout of "X:0:0".
__attribute__((noinline)) static int dotted(const char *src, size_t len, __m512i v, uint64_t dots,
                                            uint8_t *out) {
  const uint64_t act = _bzhi_u64(~0ull, (uint32_t)len);
  const uint64_t cmask = (uint64_t)_mm512_cmpeq_epi8_mask(v, colons()) & act;
  if (cmask == 0) return 0;
  const uint32_t last_colon = 63u - (uint32_t)_lzcnt_u64(cmask);
  if ((uint32_t)_tzcnt_u64(dots) <= last_colon) return vtlmks::parse_ipv6_scalar(src, len, out);
  const size_t off = (size_t)last_colon + 1;
  const size_t n4 = len - off;
  uint32_t quad = 0;
  if (!parse_ipv4_avx512_pext_strict(src + off, n4, &quad)) return vtlmks::parse_ipv6_scalar(src, len, out);
  // lanes >= off become ':' (the fill), then lanes off and off + 2 become '0'
  const __mmask64 from = (__mmask64)~_bzhi_u64(~0ull, (uint32_t)off);
  __m512i v2 = _mm512_mask_mov_epi8(v, from, ipv6_direct::colons());
  v2 = _mm512_mask_mov_epi8(v2, (__mmask64)(5ull << off), _mm512_set1_epi8('0'));
  if (body(v2, off + 3, out)) {
    __builtin_memcpy(out + 12, &quad, 4);
    return 1;
  }
  return vtlmks::parse_ipv6_scalar(src, len, out);
}

}  // namespace ipv6_direct

static inline int parse_ipv6_avx512_direct(const char *src, size_t len, uint8_t *out) {
  if (len < 2 || len > 45) [[unlikely]] return vtlmks::parse_ipv6_scalar(src, len, out);
  const __mmask64 active = (__mmask64)_bzhi_u64(~0ull, (uint32_t)len);
  const __m512i v = _mm512_mask_loadu_epi8(ipv6_direct::colons(), active, src);
  if (ipv6_direct::body(v, len, out)) [[likely]] return 1;
  const uint64_t dots = (uint64_t)_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('.'));
  if (!dots) return 0;
  return ipv6_direct::dotted(src, len, v, dots, out);
}

#endif
