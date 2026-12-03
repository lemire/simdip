// The core, on a vector holding the address and ':' in the lanes >= len.
int parse_ipv6_core(__m512i v, size_t len, uint8_t *out) {
  uint64_t live = _bzhi_u64(~0ull, len);
  uint64_t mc = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(':'));
  __m512i nib = _mm512_permutex2var_epi8(load512(hex_lo), v, load512(hex_hi));
  __m128i comp = _mm512_castsi512_si128(_mm512_maskz_compress_epi8(mc, load512(iota64)));
  __m128i prev = _mm_or_si128(_mm_bslli_si128(comp, 1), load(lane0_minus1));
  __m128i w1 = _mm_sub_epi8(comp, prev);                    // field width + 1
  uint64_t dc = mc & (mc >> 1) & (live >> 1);               // first colon of a "::"
  if (dc == 0) {                                            // eight groups
    gather_store(comp, prev, nib, out);
    __m512i fused = _mm512_ternarylogic_epi32(nib, v, _mm512_set1_epi8(0x80), 0xF8);
    uint64_t bad = _mm512_movepi8_mask(fused) & ~mc;        // not hexadecimal
    bad |= _mm_cmpgt_epu8_mask(_mm_sub_epi8(w1, _mm_set1_epi8(2)), load(wmax8));
    return _mm_popcnt_u64(mc & live) == 7 && bad == 0;
  }
  uint32_t c = _mm_popcnt_u64(mc & live);                   // "::": direct placement
  uint32_t head = _mm_popcnt_u64(mc & (dc - 1)) + (dc > 1); // fields before "::"
  __m128i j = load(iota16), h = _mm_set1_epi8(head);
  __m128i t = _mm_add_epi8(j, _mm_set1_epi8(c - 7));        // field counted from the end
  __mmask16 from_head = _mm_cmpgt_epi8_mask(h, j), from_tail = _mm_cmpge_epi8_mask(t, h);
  __m128i field = _mm_mask_mov_epi8(t, from_head, j);
  __mmask16 real = from_head | from_tail;                   // else an inserted zero group
  __m128i none = _mm_set1_epi8(-1);
  gather_store(_mm_mask_shuffle_epi8(none, real, comp, field),
               _mm_mask_shuffle_epi8(none, real, prev, field), nib, out);
  uint32_t groups = c - (dc & 1) - ((dc >> (len - 2)) & 1);
  uint64_t bad = _mm512_movepi8_mask(v) | (_mm512_movepi8_mask(nib) & ~mc);
  bad |= _blsr_u64(dc) | (groups > 7);                      // two "::", too many groups
  bad |= _mm_cmpgt_epu8_mask(w1, _mm_set1_epi8(5));         // a group of five digits
  bad |= (mc & 1 & ~dc) | ((mc >> (len - 1)) & 1 & ~(dc >> (len - 2)));  // lone ':'
  return bad == 0;
}

// "X:d.d.d.d" has the group layout of "X:0:0".
int parse_embedded_ipv4(const char *src, size_t len, __m512i v, uint64_t dots,
                        uint8_t *out) {
  uint64_t colons = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(':')) & _bzhi_u64(~0ull, len);
  if (colons == 0) return 0;
  size_t off = 64 - _lzcnt_u64(colons);                     // just past the last colon
  uint32_t quad;
  if (_tzcnt_u64(dots) < off || !parse_ipv4_avx512_pext_strict(src + off, len - off, &quad))
    return parse_ipv6_scalar(src, len, out);
  v = _mm512_mask_mov_epi8(v, ~_bzhi_u64(~0ull, off), _mm512_set1_epi8(':'));
  v = _mm512_mask_mov_epi8(v, 5ull << off, _mm512_set1_epi8('0'));
  if (!parse_ipv6_core(v, off + 3, out)) return parse_ipv6_scalar(src, len, out);
  memcpy(out + 12, &quad, 4);
  return 1;
}

int parse_ipv6_avx512_direct(const char *src, size_t len, uint8_t *out) {
  if (len < 2 || len > 45) return parse_ipv6_scalar(src, len, out);
  __m512i v = _mm512_mask_loadu_epi8(load512(colons), _bzhi_u64(~0ull, len), src);
  if (parse_ipv6_core(v, len, out)) return 1;
  uint64_t dots = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8('.'));
  return dots ? parse_embedded_ipv4(src, len, v, dots, out) : 0;
}
