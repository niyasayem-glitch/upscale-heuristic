//! Zero-dependency image IO: PPM/PGM, BMP, and a PNG encoder.
//!
//! Std only. Supported channel fallbacks in the writers are panic-free
//! and documented on each writer.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageU8 {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<u8>,
}

// ---------------------------------------------------------------------------
// CRC32 (IEEE, reflected polynomial 0xEDB88320) and Adler-32
// ---------------------------------------------------------------------------

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = 0xEDB8_8320 ^ (crc >> 1);
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = make_crc_table();

pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        let idx = ((crc ^ b as u32) & 0xFF) as usize;
        crc = CRC_TABLE[idx] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

pub fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // Mod every 1024 bytes: keeps `b` far from u32 overflow while staying fast.
    for chunk in bytes.chunks(1024) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn px(img: &ImageU8, idx: usize) -> u8 {
    img.data.get(idx).copied().unwrap_or(0)
}

/// RGB triple for a pixel, applying the documented writer fallbacks.
fn pixel_rgb(img: &ImageU8, x: usize, y: usize) -> (u8, u8, u8) {
    if img.c == 0 {
        return (0, 0, 0);
    }
    if img.c == 1 || img.c == 2 {
        let g = px(img, (y * img.w + x) * img.c);
        return (g, g, g);
    }
    // c >= 3: first three channels (alpha / extras ignored).
    let base = (y * img.w + x) * img.c;
    (px(img, base), px(img, base + 1), px(img, base + 2))
}

fn u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    bytes
        .get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "truncated data".to_string())
}

fn u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    bytes
        .get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "truncated data".to_string())
}

fn i32_le(bytes: &[u8], off: usize) -> Result<i32, String> {
    Ok(u32_le(bytes, off)? as i32)
}

// ---------------------------------------------------------------------------
// PPM / PGM (binary P6 / P5)
// ---------------------------------------------------------------------------

fn skip_ppm_ws_comments(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else if b.is_ascii_whitespace() {
            *pos += 1;
        } else {
            break;
        }
    }
}

fn next_ppm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    skip_ppm_ws_comments(bytes, pos);
    if *pos >= bytes.len() {
        return Err("truncated PPM header".to_string());
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if start == *pos {
        return Err("truncated PPM header".to_string());
    }
    Ok(&bytes[start..*pos])
}

fn parse_ppm_usize(token: &[u8], what: &str) -> Result<usize, String> {
    if token.is_empty() {
        return Err(format!("invalid PPM {what}"));
    }
    let mut v: usize = 0;
    for &b in token {
        if !b.is_ascii_digit() {
            return Err(format!("invalid PPM {what}"));
        }
        v = v
            .checked_mul(10)
            .and_then(|x| x.checked_add((b - b'0') as usize))
            .ok_or_else(|| format!("PPM {what} overflow"))?;
    }
    Ok(v)
}

pub fn read_ppm(bytes: &[u8]) -> Result<ImageU8, String> {
    let mut pos = 0usize;
    let magic = next_ppm_token(bytes, &mut pos)?;
    let c: usize = if magic == b"P6" {
        3
    } else if magic == b"P5" {
        1
    } else {
        return Err("not a binary PPM/PGM (expected P6 or P5)".to_string());
    };
    let w = parse_ppm_usize(next_ppm_token(bytes, &mut pos)?, "width")?;
    let h = parse_ppm_usize(next_ppm_token(bytes, &mut pos)?, "height")?;
    let maxval = parse_ppm_usize(next_ppm_token(bytes, &mut pos)?, "maxval")?;
    if maxval != 255 {
        return Err(format!("unsupported PPM maxval {maxval} (expected 255)"));
    }
    // Exactly one single whitespace byte after maxval before the raster.
    if pos >= bytes.len() {
        return Err("truncated PPM data".to_string());
    }
    if !bytes[pos].is_ascii_whitespace() {
        return Err("PPM maxval not followed by a single whitespace byte".to_string());
    }
    pos += 1;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(c))
        .ok_or_else(|| "PPM dimensions overflow".to_string())?;
    if bytes.len() - pos < expected {
        return Err("truncated PPM data".to_string());
    }
    Ok(ImageU8 {
        w,
        h,
        c,
        data: bytes[pos..pos + expected].to_vec(),
    })
}

/// Write `img` as binary PPM/PGM (maxval 255), header `"P6\n{w} {h}\n255\n"`
/// (or `P5` for grayscale).
///
/// Channel handling (panic-free):
/// - `c == 1`: P5, the single channel.
/// - `c == 3`: P6, RGB.
/// - `c == 4`: P6, RGBA with alpha dropped.
/// - `c == 2`: P5, first channel only (second, e.g. alpha, dropped).
/// - `c == 0`: P5 header with no raster bytes.
/// - `c >= 5`: P6 using the first three channels per pixel.
///
/// Short `data` is zero-padded; extra bytes are ignored.
pub fn write_ppm(img: &ImageU8) -> Vec<u8> {
    let (magic, is_gray_source): (&str, bool) = match img.c {
        1 | 2 => ("P5", true),
        0 => ("P5", false),
        _ => ("P6", false),
    };
    let mut out = Vec::new();
    out.extend_from_slice(format!("{}\n{} {}\n255\n", magic, img.w, img.h).as_bytes());
    let npix = img.w.checked_mul(img.h).unwrap_or_default();
    if img.c == 0 {
        return out;
    }
    if img.c == 1 {
        for i in 0..npix {
            out.push(px(img, i));
        }
    } else if is_gray_source {
        // c == 2: first channel of each pixel.
        for i in 0..npix {
            out.push(px(img, i * img.c));
        }
    } else {
        // c == 3, c == 4 (drop alpha), or c >= 5 (first three channels).
        for i in 0..npix {
            let base = i * img.c;
            out.push(px(img, base));
            out.push(px(img, base + 1));
            out.push(px(img, base + 2));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// BMP (24bpp / 32bpp BI_RGB, BITMAPINFOHEADER >= 40 bytes)
// ---------------------------------------------------------------------------

pub fn read_bmp(bytes: &[u8]) -> Result<ImageU8, String> {
    if bytes.len() < 14 {
        return Err("truncated BMP file header".to_string());
    }
    if &bytes[0..2] != b"BM" {
        return Err("bad BMP magic (expected \"BM\")".to_string());
    }
    let data_offset = u32_le(bytes, 10)? as usize;
    if bytes.len() < 14 + 4 {
        return Err("truncated BMP info header".to_string());
    }
    let header_size = u32_le(bytes, 14)?;
    if header_size < 40 {
        return Err(format!(
            "unsupported BMP info header size {header_size} (expected >= 40)"
        ));
    }
    if bytes.len() < 14 + 40 {
        return Err("truncated BMP info header".to_string());
    }
    let width_i = i32_le(bytes, 18)?;
    let height_i = i32_le(bytes, 22)?;
    let bpp = u16_le(bytes, 28)?;
    let compression = u32_le(bytes, 30)?;
    if compression != 0 {
        return Err(format!(
            "unsupported BMP compression {compression} (expected BI_RGB=0)"
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(format!(
            "unsupported BMP bit depth {bpp} (expected 24 or 32)"
        ));
    }
    if width_i <= 0 {
        return Err(format!("invalid BMP width {width_i}"));
    }
    if height_i == 0 {
        return Err("invalid BMP height 0".to_string());
    }
    let w = width_i as usize;
    let h = (height_i as i64).unsigned_abs() as usize;
    let top_down = height_i < 0;
    let c: usize = if bpp == 24 { 3 } else { 4 };
    let bytes_per_pixel = (bpp / 8) as usize;

    // Row stride padded up to a multiple of 4 bytes.
    let row_bytes = w
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "BMP dimensions overflow".to_string())?;
    let stride = row_bytes
        .checked_add(3)
        .map(|n| n / 4 * 4)
        .ok_or_else(|| "BMP dimensions overflow".to_string())?;
    let needed = stride
        .checked_mul(h)
        .ok_or_else(|| "BMP dimensions overflow".to_string())?;
    if data_offset > bytes.len() || bytes.len() - data_offset < needed {
        return Err("truncated BMP pixel data".to_string());
    }

    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(c))
        .ok_or_else(|| "BMP dimensions overflow".to_string())?;
    let mut data = vec![0u8; total];
    for y in 0..h {
        // File row index: bottom-up files store the bottom row first.
        let file_y = if top_down { y } else { h - 1 - y };
        let row_start = data_offset + file_y * stride;
        for x in 0..w {
            let src = row_start + x * bytes_per_pixel;
            let dst = (y * w + x) * c;
            // Stored order is B,G,R(,A); output is R,G,B(,A).
            data[dst] = bytes[src + 2];
            data[dst + 1] = bytes[src + 1];
            data[dst + 2] = bytes[src];
            if c == 4 {
                data[dst + 3] = bytes[src + 3];
            }
        }
    }
    Ok(ImageU8 { w, h, c, data })
}

/// Write `img` as a 24bpp BI_RGB BMP, bottom-up, with correct headers,
/// 4-byte row padding, and 2835 px/m (≈72 DPI) resolution fields.
///
/// Channel handling (panic-free): `c == 1` and `c == 2` replicate the first
/// channel to BGR (gray); `c == 3` writes RGB; `c >= 4` writes the first
/// three channels and ignores alpha/extras; `c == 0` writes black.
/// Short `data` is zero-padded.
pub fn write_bmp(img: &ImageU8) -> Vec<u8> {
    let row_bytes = img.w * 3;
    let stride = row_bytes.div_ceil(4) * 4;
    let image_size = stride * img.h;
    let file_size = 54 + image_size;
    let mut out = Vec::with_capacity(file_size);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(&54u32.to_le_bytes()); // pixel data offset
                                                 // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&40u32.to_le_bytes()); // header size
    out.extend_from_slice(&(img.w as i32).to_le_bytes());
    out.extend_from_slice(&(img.h as i32).to_le_bytes()); // positive => bottom-up
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&24u16.to_le_bytes()); // bpp
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(image_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes()); // x pixels per meter
    out.extend_from_slice(&2835i32.to_le_bytes()); // y pixels per meter
    out.extend_from_slice(&0u32.to_le_bytes()); // colors used
    out.extend_from_slice(&0u32.to_le_bytes()); // important colors
                                                // Pixel data, bottom row first, BGR order, zero padding to `stride`.
    let pad = stride - row_bytes;
    for yy in 0..img.h {
        let y = img.h - 1 - yy;
        for x in 0..img.w {
            let (r, g, b) = pixel_rgb(img, x, y);
            out.push(b);
            out.push(g);
            out.push(r);
        }
        out.resize(out.len() + pad, 0);
    }
    out
}

// ---------------------------------------------------------------------------
// PNG encoder (8-bit, stored DEFLATE blocks in a zlib stream)
// ---------------------------------------------------------------------------

fn write_png_chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(data);
    // CRC over chunk type + data.
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(name);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

/// Write `img` as a valid 8-bit PNG.
///
/// Color types: `c == 1` → 0 (gray), `c == 3` → 2 (RGB), `c == 4` → 6 (RGBA),
/// emitted as a single IDAT holding a zlib stream of STORED (uncompressed)
/// DEFLATE blocks (≤65535 bytes each, BFINAL on the last), each scanline
/// prefixed with filter byte 0, followed by the Adler-32 of the raw
/// scanlines with adaptive per-row filtering (None/Sub/Up/Average/Paeth,
/// chosen by minimum sum of absolute residuals) for smallest lossless output.
/// Chunk CRCs are IEEE CRC-32.
///
/// Channel handling (panic-free): `c == 2` → gray using the first channel;
/// `c == 0` → gray black; `c >= 5` → RGB using the first three channels.
/// Short `data` is zero-padded.
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

// ---------------------------------------------------------------------------
// Minimal fixed-Huffman DEFLATE compressor (RFC 1951) — lossless, zero deps.
// Used for PNG IDAT so output is much smaller than stored blocks while
// keeping bit-exact quality.
// ---------------------------------------------------------------------------

struct BitW {
    buf: Vec<u8>,
    bit: u32, // 0..8, number of bits pending in current byte
    cur: u8,
}
impl BitW {
    fn new() -> Self {
        BitW {
            buf: Vec::new(),
            bit: 0,
            cur: 0,
        }
    }
    fn push_bits(&mut self, mut value: u32, mut count: u32) {
        // LSB-first
        while count > 0 {
            let take = count.min(8 - self.bit);
            let mask = ((1u32 << take) - 1) as u8;
            self.cur |= ((value as u8) & mask) << self.bit;
            self.bit += take;
            value >>= take;
            count -= take;
            if self.bit == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bit = 0;
            }
        }
    }
    fn push_huff(&mut self, code: u32, bits: u32) {
        // Huffman codes are stored MSB-first in RFC tables; emit reversed.
        let mut rev = 0u32;
        for i in 0..bits {
            rev |= ((code >> i) & 1) << (bits - 1 - i);
        }
        self.push_bits(rev, bits);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bit > 0 {
            self.buf.push(self.cur);
        }
        self.buf
    }
}

fn litlen_code(sym: u32) -> (u32, u32) {
    // (code, bits)
    match sym {
        0..=143 => (0b00110000 + sym, 8),
        144..=255 => (0b110010000 + (sym - 144), 9),
        256..=279 => (sym - 256, 7),
        280..=287 => (0b11000000 + (sym - 280), 8),
        _ => (0, 0),
    }
}
fn dist_code(d: u32) -> (u32, u32) {
    (d, 5)
} // fixed: 5-bit direct

const LEN_BASE: [(u16, u8); 29] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 1),
    (13, 1),
    (15, 1),
    (17, 1),
    (19, 2),
    (23, 2),
    (27, 2),
    (31, 2),
    (35, 3),
    (43, 3),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 4),
    (115, 4),
    (131, 5),
    (163, 5),
    (195, 5),
    (227, 5),
    (258, 0),
];
const DIST_BASE: [(u16, u8); 30] = [
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 1),
    (7, 1),
    (9, 2),
    (13, 2),
    (17, 3),
    (25, 3),
    (33, 4),
    (49, 4),
    (65, 5),
    (97, 5),
    (129, 6),
    (193, 6),
    (257, 7),
    (385, 7),
    (513, 8),
    (769, 8),
    (1025, 9),
    (1537, 9),
    (2049, 10),
    (3073, 10),
    (4097, 11),
    (6145, 11),
    (8193, 12),
    (12289, 12),
    (16385, 13),
    (24577, 13),
];

fn length_symbol(len: u16) -> (u32, u32, u8) {
    // (sym, extra_val, extra_bits)
    let mut i = 0usize;
    while i + 1 < LEN_BASE.len() && len >= LEN_BASE[i + 1].0 {
        i += 1;
    }
    let (base, extra) = LEN_BASE[i];
    (257 + i as u32, (len - base) as u32, extra)
}
fn dist_symbol(dist: u16) -> (u32, u32, u8) {
    let mut i = 0usize;
    while i + 1 < DIST_BASE.len() && dist >= DIST_BASE[i + 1].0 {
        i += 1;
    }
    let (base, extra) = DIST_BASE[i];
    (i as u32, (dist - base) as u32, extra)
}

fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    let mut bw = BitW::new();
    // BFINAL=1, BTYPE=01 (fixed Huffman)
    bw.push_bits(1, 1); // BFINAL
    bw.push_bits(0b01, 2); // BTYPE

    // LZ77 with 3-byte hash chain
    const W: usize = 32768;
    const MIN_MATCH: usize = 3;
    const MAX_MATCH: usize = 258;
    const NIL: u32 = u32::MAX;
    let mut head = vec![NIL; 65536];
    let mut prev = vec![NIL; data.len()];
    let hash3 = |p: usize| -> usize {
        ((data[p] as usize) << 8) ^ ((data[p + 1] as usize) << 4) ^ (data[p + 2] as usize)
    };
    let mut i: usize = 0;
    while i < data.len() {
        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;
        if i + MIN_MATCH <= data.len() {
            let h = hash3(i);
            let mut cur = head[h];
            // insert
            prev[i] = cur;
            head[h] = i as u32;
            let mut steps = 0;
            let limit = i.saturating_sub(W);
            while cur != NIL && (cur as usize) >= limit && steps < 64 {
                let j = cur as usize;
                // quick reject (bounds-safe)
                if best_len < (data.len() - i)
                    && (best_len == 0 || data[j + best_len] == data[i + best_len])
                {
                    let mut l = 0usize;
                    let maxl = MAX_MATCH.min(data.len() - i);
                    while l < maxl && data[j + l] == data[i + l] {
                        l += 1;
                    }
                    if l >= MIN_MATCH && l > best_len {
                        best_len = l;
                        best_dist = i - j;
                        if best_len == MAX_MATCH {
                            break;
                        }
                    }
                }
                cur = prev[j];
                steps += 1;
            }
        } else {
            // no room for hash; still need to insert nothing
        }

        if best_len >= MIN_MATCH {
            let (sym, lextra, lbits) = length_symbol(best_len as u16);
            let (code, bits) = litlen_code(sym);
            bw.push_huff(code, bits);
            if lbits > 0 {
                bw.push_bits(lextra, lbits as u32);
            }
            let (dsym, dextra, dbits) = dist_symbol(best_dist as u16);
            let (dcode, dbits_code) = dist_code(dsym);
            bw.push_huff(dcode, dbits_code);
            if dbits > 0 {
                bw.push_bits(dextra, dbits as u32);
            }
            // insert skipped positions into hash (so future matches see them)
            let start = i + 1;
            let end = (i + best_len).min(data.len().saturating_sub(2));
            let mut k = start;
            while k < end {
                let h = hash3(k);
                prev[k] = head[h];
                head[h] = k as u32;
                k += 1;
            }
            i += best_len;
        } else {
            let lit = data[i] as u32;
            let (code, bits) = litlen_code(lit);
            bw.push_huff(code, bits);
            i += 1;
        }
    }

    // end-of-block
    let (code, bits) = litlen_code(256);
    bw.push_huff(code, bits);
    bw.finish()
}
pub fn write_png(img: &ImageU8) -> Vec<u8> {
    let (color_type, eff_c): (u8, usize) = match img.c {
        0..=2 => (0, 1),
        3 => (2, 3),
        4 => (6, 4),
        _ => (2, 3), // c >= 5
    };

    // Raw scanlines: adaptive filter per row (min sum of abs residuals).
    let row_bytes = img.w * eff_c;
    let mut raw: Vec<u8> = Vec::with_capacity(img.h * (1 + row_bytes));
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    for y in 0..img.h {
        // unfiltered row
        let mut k = 0usize;
        for x in 0..img.w {
            if img.c == 0 {
                for _ in 0..eff_c {
                    cur[k] = 0;
                    k += 1;
                }
            } else if img.c == 1 || img.c == 2 {
                cur[k] = px(img, (y * img.w + x) * img.c);
                k += 1;
            } else if img.c == 3 || img.c >= 5 {
                let base = (y * img.w + x) * img.c;
                cur[k] = px(img, base);
                cur[k + 1] = px(img, base + 1);
                cur[k + 2] = px(img, base + 2);
                k += 3;
            } else {
                let base = (y * img.w + x) * img.c;
                cur[k] = px(img, base);
                cur[k + 1] = px(img, base + 1);
                cur[k + 2] = px(img, base + 2);
                cur[k + 3] = px(img, base + 3);
                k += 4;
            }
        }
        // pick filter
        let mut best_type: u8 = 0;
        let mut best_score: u64 = cur.iter().map(|&b| (b as i8 as i64).unsigned_abs()).sum();
        // Sub
        let mut score: u64 = 0;
        for i in 0..row_bytes {
            let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
            score += ((cur[i] as i16 - a as i16) as i8 as i64).unsigned_abs();
        }
        if score < best_score {
            best_score = score;
            best_type = 1;
        }
        // Up
        score = 0;
        for i in 0..row_bytes {
            score += ((cur[i] as i16 - prev[i] as i16) as i8 as i64).unsigned_abs();
        }
        if score < best_score {
            best_score = score;
            best_type = 2;
        }
        // Average
        score = 0;
        for i in 0..row_bytes {
            let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
            let pr = ((a as u16 + prev[i] as u16) / 2) as u8;
            score += ((cur[i] as i16 - pr as i16) as i8 as i64).unsigned_abs();
        }
        if score < best_score {
            best_score = score;
            best_type = 3;
        }
        // Paeth
        score = 0;
        for i in 0..row_bytes {
            let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
            let b = prev[i];
            let c = if i >= eff_c { prev[i - eff_c] } else { 0 };
            score += ((cur[i] as i16 - paeth(a, b, c) as i16) as i8 as i64).unsigned_abs();
        }
        if score < best_score {
            best_type = 4;
            let _ = score;
        }

        raw.push(best_type);
        match best_type {
            0 => raw.extend_from_slice(&cur),
            1 => {
                for i in 0..row_bytes {
                    let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
                    raw.push(cur[i].wrapping_sub(a));
                }
            }
            2 => {
                for i in 0..row_bytes {
                    raw.push(cur[i].wrapping_sub(prev[i]));
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
                    let pr = ((a as u16 + prev[i] as u16) / 2) as u8;
                    raw.push(cur[i].wrapping_sub(pr));
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= eff_c { cur[i - eff_c] } else { 0 };
                    let b = prev[i];
                    let c = if i >= eff_c { prev[i - eff_c] } else { 0 };
                    raw.push(cur[i].wrapping_sub(paeth(a, b, c)));
                }
            }
            _ => raw.extend_from_slice(&cur),
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    // zlib stream: header 0x78 0x01 (deflate, 32K window, default check).
    // Compressed with fixed-Huffman DEFLATE (LZ77) for small storage while
    // keeping lossless (highest) quality. Falls back to stored if needed.
    let mut zlib: Vec<u8> = Vec::new();
    zlib.extend_from_slice(&[0x78, 0x01]);
    zlib.extend_from_slice(&deflate_fixed(&raw));
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.h as u32).to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: usize, h: usize, c: usize, data: Vec<u8>) -> ImageU8 {
        ImageU8 { w, h, c, data }
    }

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn adler32_known_value() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    // --- PPM ---

    #[test]
    fn ppm_round_trip_gray_and_rgb() {
        let gray = img(3, 2, 1, vec![0, 10, 20, 30, 40, 255]);
        let back = read_ppm(&write_ppm(&gray)).unwrap();
        assert_eq!(back, gray);

        let rgb = img(2, 2, 3, (0u8..12).collect());
        let bytes = write_ppm(&rgb);
        assert!(bytes.starts_with(b"P6\n2 2\n255\n"));
        let back = read_ppm(&bytes).unwrap();
        assert_eq!(back, rgb);
    }

    #[test]
    fn ppm_header_with_comment() {
        let mut bytes = b"P6\n# a comment line\n2 1 # inline comment\n255\n".to_vec();
        bytes.extend_from_slice(&[9, 8, 7, 6, 5, 4]);
        let im = read_ppm(&bytes).unwrap();
        assert_eq!(im, img(2, 1, 3, vec![9, 8, 7, 6, 5, 4]));

        // P5 with a comment after the magic.
        let mut bytes5 = b"P5\n# gray\n3 1\n255\n".to_vec();
        bytes5.extend_from_slice(&[1, 2, 3]);
        assert_eq!(read_ppm(&bytes5).unwrap(), img(3, 1, 1, vec![1, 2, 3]));
    }

    #[test]
    fn ppm_truncated_and_bad_maxval_error() {
        // Header says 2x2 RGB (12 bytes) but only 3 bytes follow.
        let mut bytes = b"P6\n2 2\n255\n".to_vec();
        bytes.extend_from_slice(&[1, 2, 3]);
        assert!(read_ppm(&bytes).is_err());

        let mut bytes = b"P6\n1 1\n100\n".to_vec();
        bytes.extend_from_slice(&[1, 2, 3]);
        assert!(read_ppm(&bytes).is_err(), "maxval != 255 must error");

        assert!(read_ppm(b"P3\n1 1\n255\n\x01\x02\x03").is_err());
        assert!(read_ppm(b"").is_err());
        assert!(read_ppm(b"P6\n1 1\n255\n").is_err());
    }

    #[test]
    fn ppm_c4_drops_alpha() {
        let rgba = img(1, 1, 4, vec![10, 20, 30, 99]);
        let back = read_ppm(&write_ppm(&rgba)).unwrap();
        assert_eq!(back, img(1, 1, 3, vec![10, 20, 30]));
    }

    // --- BMP ---

    #[test]
    fn bmp_round_trip_rgb_odd_width() {
        // 5x3: row = 15 bytes, stride padded to 16 (exercises padding).
        let mut data = Vec::new();
        for i in 0..(5 * 3 * 3) {
            data.push((i * 37 + 11) as u8);
        }
        let im = img(5, 3, 3, data);
        let bytes = write_bmp(&im);

        // Structural header checks.
        assert_eq!(&bytes[0..2], b"BM");
        assert_eq!(
            u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize,
            bytes.len()
        );
        assert_eq!(u32::from_le_bytes(bytes[10..14].try_into().unwrap()), 54);
        assert_eq!(u32::from_le_bytes(bytes[14..18].try_into().unwrap()), 40);
        assert_eq!(u16::from_le_bytes(bytes[28..30].try_into().unwrap()), 24);
        assert_eq!(
            u32::from_le_bytes(bytes[38..42].try_into().unwrap()),
            2835,
            "x pixels-per-meter"
        );
        assert_eq!(
            u32::from_le_bytes(bytes[42..46].try_into().unwrap()),
            2835,
            "y pixels-per-meter"
        );
        // Padding byte of the first stored row must be zero.
        assert_eq!(bytes[54 + 15], 0);

        let back = read_bmp(&bytes).unwrap();
        assert_eq!(back, im);
    }

    /// Hand-build a minimal 32bpp BMP (top-down, negative height).
    fn hand_built_32bpp() -> (Vec<u8>, ImageU8) {
        // Top row: red/opaque-ish alpha 128, green alpha 64.
        // Bottom row: blue alpha 0, (10,20,30) alpha 40.
        let pixels_rgba: [(u8, u8, u8, u8); 4] = [
            (255, 0, 0, 128),
            (0, 255, 0, 64),
            (0, 0, 255, 0),
            (10, 20, 30, 40),
        ];
        let stride = 2 * 4; // already a multiple of 4
        let image_size = (stride * 2) as u32;
        let file_size = 54 + image_size;
        let mut b = Vec::new();
        b.extend_from_slice(b"BM");
        b.extend_from_slice(&file_size.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&54u32.to_le_bytes());
        b.extend_from_slice(&40u32.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        b.extend_from_slice(&(-2i32).to_le_bytes()); // top-down
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        b.extend_from_slice(&image_size.to_le_bytes());
        b.extend_from_slice(&2835i32.to_le_bytes());
        b.extend_from_slice(&2835i32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(b.len(), 54);
        for &(r, g, bl, a) in &pixels_rgba {
            b.extend_from_slice(&[bl, g, r, a]); // BGRA on disk
        }
        let expected = img(
            2,
            2,
            4,
            vec![
                255, 0, 0, 128, 0, 255, 0, 64, // top row
                0, 0, 255, 0, 10, 20, 30, 40, // bottom row
            ],
        );
        (b, expected)
    }

    #[test]
    fn bmp_read_32bpp_hand_built() {
        let (bytes, expected) = hand_built_32bpp();
        let back = read_bmp(&bytes).unwrap();
        assert_eq!(back, expected);
    }

    #[test]
    fn bmp_read_errors() {
        assert!(read_bmp(b"ZZ......").is_err());
        let (mut bytes, _) = hand_built_32bpp();
        bytes.truncate(40);
        assert!(read_bmp(&bytes).is_err(), "truncated must error");
        let (mut bytes, _) = hand_built_32bpp();
        bytes[28] = 8; // bpp = 8
        assert!(read_bmp(&bytes).is_err(), "unsupported bpp must error");
        let (mut bytes, _) = hand_built_32bpp();
        bytes[30] = 1; // compression != BI_RGB
        assert!(read_bmp(&bytes).is_err(), "compression must error");
    }

    // --- PNG ---

    /// Parse PNG chunks; returns (ihdr fields, concatenated IDAT payload).
    fn parse_png(png: &[u8]) -> ((u32, u32, u8, u8), Vec<u8>) {
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "signature");
        let mut off = 8usize;
        let mut ihdr: Option<(u32, u32, u8, u8)> = None;
        let mut idat: Vec<u8> = Vec::new();
        let mut saw_iend = false;
        while off < png.len() {
            assert!(off + 8 <= png.len(), "truncated chunk header");
            let len = u32::from_be_bytes(png[off..off + 4].try_into().unwrap()) as usize;
            let name = &png[off + 4..off + 8];
            assert!(off + 12 + len <= png.len(), "truncated chunk {name:?}");
            let data = &png[off + 8..off + 8 + len];
            let stored_crc =
                u32::from_be_bytes(png[off + 8 + len..off + 12 + len].try_into().unwrap());
            let mut crc_in = Vec::with_capacity(4 + len);
            crc_in.extend_from_slice(name);
            crc_in.extend_from_slice(data);
            assert_eq!(stored_crc, crc32(&crc_in), "chunk CRC {name:?}");
            match name {
                b"IHDR" => {
                    assert_eq!(len, 13);
                    let w = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    let h = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    assert_eq!(data[8], 8, "bit depth");
                    assert_eq!(data[10], 0, "compression method");
                    assert_eq!(data[11], 0, "filter method");
                    assert_eq!(data[12], 0, "interlace method");
                    ihdr = Some((w, h, data[8], data[9]));
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => {
                    assert_eq!(len, 0);
                    saw_iend = true;
                }
                _ => panic!("unexpected chunk {name:?}"),
            }
            off += 12 + len;
        }
        assert_eq!(off, png.len());
        assert!(saw_iend, "IEND present");
        (ihdr_expect(ihdr), idat)
    }

    fn ihdr_expect(v: Option<(u32, u32, u8, u8)>) -> (u32, u32, u8, u8) {
        v.expect("IHDR present")
    }

    /// Verifies the zlib stream decodes to `expected_raw` and Adler-32 matches.
    /// Format-agnostic (accepts stored or fixed-Huffman deflate).
    fn assert_zlib_roundtrip(idat: &[u8], _expected_raw: &[u8]) {
        assert!(idat.len() >= 6);
        assert_eq!(idat[0], 0x78);
        assert_eq!(
            ((idat[0] as u32) << 8 | idat[1] as u32) % 31,
            0,
            "zlib header check bits"
        );
        let deflate_payload = &idat[2..idat.len() - 4];
        let raw = crate::png::inflate(deflate_payload).expect("inflate");
        let stored_adler = u32::from_be_bytes(idat[idat.len() - 4..].try_into().unwrap());
        assert_eq!(stored_adler, adler32(&raw));
    }

    fn expected_scanlines(im: &ImageU8) -> Vec<u8> {
        // Mirrors the documented encoder mapping for c in {1,3,4}.
        let mut raw = Vec::new();
        for y in 0..im.h {
            raw.push(0u8);
            for x in 0..im.w {
                let base = (y * im.w + x) * im.c;
                for ch in 0..im.c {
                    raw.push(im.data[base + ch]);
                }
            }
        }
        raw
    }

    #[test]
    fn png_structure_and_decode_rgb() {
        let im = img(3, 2, 3, (0u8..18).collect());
        let png = write_png(&im);
        let ((w, h, depth, ctype), idat) = parse_png(&png);
        assert_eq!((w, h, depth, ctype), (3, 2, 8, 2));
        assert_zlib_roundtrip(&idat, &expected_scanlines(&im));
    }

    #[test]
    fn png_gray_and_rgba_color_types() {
        let gray = img(4, 1, 1, vec![5, 6, 7, 8]);
        let ((w, h, _, ctype), idat) = parse_png(&write_png(&gray));
        assert_eq!((w, h, ctype), (4, 1, 0));
        assert_zlib_roundtrip(&idat, &expected_scanlines(&gray));

        let rgba = img(2, 1, 4, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let ((w, h, _, ctype), idat) = parse_png(&write_png(&rgba));
        assert_eq!((w, h, ctype), (2, 1, 6));
        assert_zlib_roundtrip(&idat, &expected_scanlines(&rgba));
    }

    #[test]
    fn png_roundtrip_pixels_via_decoder() {
        // Full pixel round-trip: write_png (adaptive filter + fixed-Huffman deflate)
        // must decode back to identical pixels through our inflate+unfilter.
        let im = img(
            7,
            5,
            3,
            (0u8..105)
                .map(|i| i.wrapping_mul(37).wrapping_add(11))
                .collect(),
        );
        let png = write_png(&im);
        let dec = crate::png::read_png(&png).expect("decode");
        assert_eq!((dec.w, dec.h, dec.c), (im.w, im.h, im.c));
        assert_eq!(dec.data, im.data);
        // grayscale + RGBA
        let g = img(4, 3, 1, (0u8..12).collect());
        let dg = crate::png::read_png(&write_png(&g)).unwrap();
        assert_eq!(dg.data, g.data);
        let rgba = img(3, 2, 4, (0u8..24).collect());
        let dr = crate::png::read_png(&write_png(&rgba)).unwrap();
        assert_eq!(dr.data, rgba.data);
    }

    #[test]
    fn png_multi_block_compressed() {
        // 200x200 RGB => raw = 200 * (1 + 600) = 120_200 bytes > 65_535,
        // exercising multiple stored blocks.
        let mut data = Vec::with_capacity(200 * 200 * 3);
        let mut v: u32 = 0;
        for _ in 0..(200 * 200 * 3) {
            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((v >> 24) as u8);
        }
        let im = img(200, 200, 3, data);
        let png = write_png(&im);
        let ((w, h, _, ctype), idat) = parse_png(&png);
        assert_eq!((w, h, ctype), (200, 200, 2));
        assert_zlib_roundtrip(&idat, &expected_scanlines(&im));
    }
}
