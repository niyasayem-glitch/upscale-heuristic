//! Zero-dependency PNG decoder (8-bit, non-interlaced) with a raw
//! DEFLATE (RFC 1951) inflater. Standard library only.
//!
//! [`inflate`] consumes a *raw* DEFLATE stream: there is no zlib
//! wrapper (no 2-byte zlib header and no Adler-32 trailer). Callers
//! holding a zlib stream must strip those themselves — [`read_png`]
//! does exactly that for PNG IDAT data.

/// A decoded 8-bit image, rows top-to-bottom, channels interleaved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageU8 {
    pub w: usize,
    pub h: usize,
    /// Channels per pixel: 1 (gray), 3 (RGB) or 4 (RGBA).
    pub c: usize,
    pub data: Vec<u8>,
}

// =====================================================================
// DEFLATE (RFC 1951) inflater
// =====================================================================

/// LSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    /// Index (0..8) of the next bit to consume inside `data[byte_pos]`.
    bit_pos: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        if self.byte_pos >= self.data.len() {
            return Err("inflate: truncated stream".to_string());
        }
        let bit = u32::from((self.data[self.byte_pos] >> self.bit_pos) & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    /// Read `n` bits, first bit read is the least-significant bit.
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        let mut value: u32 = 0;
        for i in 0..n {
            value |= self.read_bit()? << i;
        }
        Ok(value)
    }

    /// Discard bits remaining in the current byte (stored blocks).
    fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], String> {
        debug_assert_eq!(self.bit_pos, 0);
        let end = self
            .byte_pos
            .checked_add(count)
            .ok_or_else(|| "inflate: stored block too large".to_string())?;
        if end > self.data.len() {
            return Err("inflate: truncated stored block".to_string());
        }
        let out = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(out)
    }
}

/// Canonical Huffman decoder built from code lengths.
///
/// Codes are decoded bit-by-bit in canonical order: the accumulating
/// code is compared against the first code of each length and the
/// count of codes of that length. Symbols are stored sorted by
/// (length, symbol), which is canonical order.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_len: u8,
}

impl Huffman {
    /// Build from code `lengths` (index = symbol). `max_allowed` is
    /// the largest permitted code length (15 generally, 7 for the
    /// code-length code in dynamic blocks).
    ///
    /// Oversubscribed tables (Kraft sum > 1) are rejected. Incomplete
    /// tables are tolerated (DEFLATE permits e.g. a single one-bit
    /// distance code); bit patterns not covered by the table are
    /// rejected at decode time. An all-zero table builds an empty
    /// decoder (needed for dynamic blocks with no distance codes);
    /// attempting to decode from it is an error.
    fn new(lengths: &[u8], max_allowed: u8, name: &str) -> Result<Huffman, String> {
        let mut counts = [0u16; 16];
        let mut max_len: u8 = 0;
        for &len in lengths {
            if len > max_allowed {
                return Err(format!(
                    "inflate: {name} code length {len} exceeds maximum {max_allowed}"
                ));
            }
            if len > 0 {
                counts[len as usize] = counts[len as usize]
                    .checked_add(1)
                    .ok_or_else(|| format!("inflate: {name} code length overflow"))?;
                if len > max_len {
                    max_len = len;
                }
            }
        }
        // Kraft check for oversubscription.
        let mut left: i64 = 1;
        for len in 1..=max_len {
            left <<= 1;
            left -= i64::from(counts[len as usize]);
            if left < 0 {
                return Err(format!("inflate: oversubscribed {name} Huffman code"));
            }
        }
        // Place symbols in canonical order (by length, then symbol).
        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        let mut symbols = vec![0u16; total];
        let mut offsets = [0usize; 16];
        for len in 1..max_len {
            offsets[(len + 1) as usize] = offsets[len as usize] + usize::from(counts[len as usize]);
        }
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let slot = &mut offsets[len as usize];
                symbols[*slot] = sym as u16;
                *slot += 1;
            }
        }
        Ok(Huffman {
            counts,
            symbols,
            max_len,
        })
    }

    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        if self.max_len == 0 {
            return Err("inflate: decode from empty Huffman code".to_string());
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=self.max_len {
            code = (code << 1) | reader.read_bit()? as i32;
            let count = i32::from(self.counts[len as usize]);
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
        }
        Err("inflate: invalid Huffman code".to_string())
    }
}

const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// Order in which dynamic-block code-length code lengths are read.
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_lit_lengths() -> [u8; 288] {
    let mut lengths = [0u8; 288];
    for (i, len) in lengths.iter_mut().enumerate() {
        *len = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8, // 280..=287
        };
    }
    lengths
}

fn fixed_tables() -> Result<(Huffman, Huffman), String> {
    let lit = Huffman::new(&fixed_lit_lengths(), 15, "literal/length")?;
    let dist_lengths = [5u8; 32];
    let dist = Huffman::new(&dist_lengths, 15, "distance")?;
    Ok((lit, dist))
}

fn dynamic_tables(reader: &mut BitReader) -> Result<(Huffman, Huffman), String> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 288 {
        return Err("inflate: HLIT exceeds 288".to_string());
    }
    if hdist > 32 {
        return Err("inflate: HDIST exceeds 32".to_string());
    }
    let mut cl_lengths = [0u8; 19];
    for &index in CL_ORDER.iter().take(hclen) {
        cl_lengths[index] = reader.read_bits(3)? as u8;
    }
    let cl = Huffman::new(&cl_lengths, 7, "code-length")?;

    let total = hlit + hdist;
    let mut lengths: Vec<u8> = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = match lengths.last() {
                    Some(&p) => p,
                    None => return Err("inflate: repeat code with no previous length".to_string()),
                };
                let repeat = 3 + reader.read_bits(2)? as usize;
                if lengths.len() + repeat > total {
                    return Err("inflate: repeated code lengths exceed HLIT+HDIST".to_string());
                }
                for _ in 0..repeat {
                    lengths.push(prev);
                }
            }
            17 => {
                let repeat = 3 + reader.read_bits(3)? as usize;
                if lengths.len() + repeat > total {
                    return Err("inflate: repeated code lengths exceed HLIT+HDIST".to_string());
                }
                let new_len = lengths.len() + repeat;
                lengths.resize(new_len, 0);
            }
            18 => {
                let repeat = 11 + reader.read_bits(7)? as usize;
                if lengths.len() + repeat > total {
                    return Err("inflate: repeated code lengths exceed HLIT+HDIST".to_string());
                }
                let new_len = lengths.len() + repeat;
                lengths.resize(new_len, 0);
            }
            _ => return Err("inflate: invalid code-length symbol".to_string()),
        }
    }

    let lit_lengths = &lengths[..hlit];
    if hlit <= 256 || lit_lengths[256] == 0 {
        return Err("inflate: missing end-of-block code".to_string());
    }
    let lit = Huffman::new(lit_lengths, 15, "literal/length")?;
    let dist = Huffman::new(&lengths[hlit..], 15, "distance")?;
    Ok((lit, dist))
}

fn inflate_block(
    reader: &mut BitReader,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let sym = lit.decode(reader)?;
        match sym {
            0..=255 => out.push(sym as u8),
            256 => return Ok(()),
            257..=285 => {
                let idx = (sym - 257) as usize;
                let length = LENGTH_BASE[idx] + reader.read_bits(LENGTH_EXTRA[idx])?;
                let dsym = dist.decode(reader)?;
                if dsym > 29 {
                    return Err(format!("inflate: invalid distance symbol {dsym}"));
                }
                let didx = dsym as usize;
                let distance = DIST_BASE[didx] + reader.read_bits(DIST_EXTRA[didx])?;
                let distance = distance as usize;
                if distance == 0 || distance > out.len() {
                    return Err(format!(
                        "inflate: distance {distance} exceeds output length {}",
                        out.len()
                    ));
                }
                for _ in 0..length {
                    let byte = out[out.len() - distance];
                    out.push(byte);
                }
            }
            _ => return Err(format!("inflate: invalid literal/length symbol {sym}")),
        }
    }
}

/// Decompress a raw DEFLATE stream (RFC 1951), supporting stored,
/// fixed-Huffman and dynamic-Huffman blocks.
///
/// The input must be raw DEFLATE with **no zlib wrapper**: do not pass
/// the 2-byte zlib header or the trailing Adler-32. Trailing padding
/// bits in the final byte are ignored.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut reader = BitReader::new(data);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                // Stored block: skip to a byte boundary, then LEN/NLEN.
                reader.align_to_byte();
                let header = reader.read_bytes(4)?;
                let len = u16::from_le_bytes([header[0], header[1]]) as usize;
                let nlen = u16::from_le_bytes([header[2], header[3]]);
                if nlen != !(len as u16) {
                    return Err("inflate: stored block LEN/NLEN mismatch".to_string());
                }
                // Copy out before releasing the borrow of `data` via reader.
                let payload_start = reader.byte_pos;
                let payload_end = payload_start + len;
                if payload_end > data.len() {
                    return Err("inflate: truncated stored block".to_string());
                }
                out.extend_from_slice(&data[payload_start..payload_end]);
                reader.byte_pos = payload_end;
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_block(&mut reader, &lit, &dist, &mut out)?;
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut reader)?;
                inflate_block(&mut reader, &lit, &dist, &mut out)?;
            }
            _ => return Err("inflate: reserved block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

// =====================================================================
// CRC-32 (PNG) and Adler-32 (zlib)
// =====================================================================

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = make_crc_table();

fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = crc;
    for &byte in data {
        c = CRC_TABLE[((c ^ u32::from(byte)) & 0xFF) as usize] ^ (c >> 8);
    }
    c
}

#[cfg(test)]
fn crc32(data: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // Process in chunks so a and b stay well inside u32 range.
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

// =====================================================================
// PNG reader
// =====================================================================

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn paeth(a: i32, b: i32, c: i32) -> u8 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Decode an 8-bit, non-interlaced PNG from `bytes`.
///
/// Supported color types: 0 (grayscale, c=1), 2 (RGB, c=3) and
/// 6 (RGBA, c=4). Bit depth other than 8, interlacing, and the other
/// color types are errors. Chunk CRCs are verified; the zlib stream
/// in the concatenated IDAT data has its header checked and, when a
/// 4-byte Adler-32 trailer is present, verified.
pub fn read_png(bytes: &[u8]) -> Result<ImageU8, String> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err("png: bad signature".to_string());
    }

    let mut width: usize = 0;
    let mut height: usize = 0;
    let mut channels: usize = 0;
    let mut seen_ihdr = false;
    let mut seen_iend = false;
    let mut idat: Vec<u8> = Vec::new();

    let mut pos: usize = PNG_SIGNATURE.len();
    let mut chunk_index: usize = 0;
    while pos < bytes.len() {
        if bytes.len() - pos < 8 {
            return Err("png: truncated chunk header".to_string());
        }
        let length = be_u32(&bytes[pos..pos + 4]) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        if !ctype.iter().all(|b| b.is_ascii_alphabetic()) {
            return Err("png: invalid chunk type".to_string());
        }
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(length)
            .ok_or_else(|| "png: chunk length overflow".to_string())?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| "png: chunk length overflow".to_string())?;
        if crc_end > bytes.len() {
            return Err("png: truncated chunk".to_string());
        }
        let data = &bytes[data_start..data_end];
        let stored_crc = be_u32(&bytes[data_end..crc_end]);
        let computed_crc = crc32_update(0xFFFF_FFFF, ctype);
        let computed_crc = crc32_update(computed_crc, data) ^ 0xFFFF_FFFF;
        if computed_crc != stored_crc {
            return Err(format!(
                "png: CRC mismatch in {} chunk",
                String::from_utf8_lossy(ctype)
            ));
        }

        if chunk_index == 0 && ctype != b"IHDR" {
            return Err("png: first chunk is not IHDR".to_string());
        }

        match ctype {
            b"IHDR" => {
                if seen_ihdr {
                    return Err("png: duplicate IHDR chunk".to_string());
                }
                if data.len() != 13 {
                    return Err("png: IHDR chunk has wrong length".to_string());
                }
                width = be_u32(&data[0..4]) as usize;
                height = be_u32(&data[4..8]) as usize;
                if width == 0 || height == 0 {
                    return Err("png: width and height must be > 0".to_string());
                }
                let bit_depth = data[8];
                let color_type = data[9];
                let compression = data[10];
                let filter_method = data[11];
                let interlace = data[12];
                if bit_depth != 8 {
                    return Err(format!(
                        "png: unsupported bit depth {bit_depth} (only 8 is supported)"
                    ));
                }
                channels = match color_type {
                    0 => 1,
                    2 => 3,
                    6 => 4,
                    other => {
                        return Err(format!(
                            "png: unsupported color type {other} (only 0, 2, 6 are supported)"
                        ))
                    }
                };
                if compression != 0 {
                    return Err(format!("png: unsupported compression method {compression}"));
                }
                if filter_method != 0 {
                    return Err(format!("png: unsupported filter method {filter_method}"));
                }
                if interlace != 0 {
                    return Err("png: interlaced images are not supported".to_string());
                }
                seen_ihdr = true;
            }
            b"IDAT" => {
                if !seen_ihdr {
                    return Err("png: IDAT before IHDR".to_string());
                }
                idat.extend_from_slice(data);
            }
            b"IEND" => {
                if !data.is_empty() {
                    return Err("png: IEND chunk has wrong length".to_string());
                }
                seen_iend = true;
                break;
            }
            _ => {
                // Unknown critical chunks (uppercase first letter) are
                // an error per the PNG spec; ancillary chunks skip.
                if ctype[0].is_ascii_uppercase() {
                    return Err(format!(
                        "png: unsupported critical chunk {}",
                        String::from_utf8_lossy(ctype)
                    ));
                }
            }
        }

        pos = crc_end;
        chunk_index += 1;
    }

    if !seen_ihdr {
        return Err("png: missing IHDR chunk".to_string());
    }
    if idat.is_empty() {
        return Err("png: missing IDAT data".to_string());
    }
    if !seen_iend {
        return Err("png: missing IEND chunk (truncated file?)".to_string());
    }

    // Strip the 2-byte zlib header; verify the Adler-32 trailer when
    // the stream is long enough to carry one.
    if idat.len() < 2 {
        return Err("png: truncated zlib header in IDAT".to_string());
    }
    let cmf = idat[0];
    let flg = idat[1];
    if cmf & 0x0F != 8 {
        return Err("png: zlib compression method is not DEFLATE (CM != 8)".to_string());
    }
    if cmf >> 4 > 7 {
        return Err("png: zlib window size exceeds 32K".to_string());
    }
    if (u32::from(cmf) * 256 + u32::from(flg)) % 31 != 0 {
        return Err("png: zlib header check bits are wrong".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("png: zlib preset dictionary is not supported".to_string());
    }
    let raw = inflate(&idat[2..])?;

    if idat.len() >= 6 {
        let trailer = &idat[idat.len() - 4..];
        let stored_adler = be_u32(trailer);
        if stored_adler != adler32(&raw) {
            return Err("png: Adler-32 mismatch in IDAT stream".to_string());
        }
    }

    // Validate decompressed size before allocating the output.
    let stride = width
        .checked_mul(channels)
        .ok_or_else(|| "png: image dimensions overflow".to_string())?;
    let row_len = stride
        .checked_add(1)
        .ok_or_else(|| "png: image dimensions overflow".to_string())?;
    let expected_len = row_len
        .checked_mul(height)
        .ok_or_else(|| "png: image dimensions overflow".to_string())?;
    if raw.len() != expected_len {
        return Err(format!(
            "png: decompressed data has length {} but expected {expected_len}",
            raw.len()
        ));
    }

    // Unfilter scanlines. Bytes per pixel = channels (bit depth 8).
    let bpp = channels;
    let mut out: Vec<u8> = Vec::with_capacity(stride * height);
    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    for y in 0..height {
        let row_start = y * row_len;
        let filter = raw[row_start];
        if filter > 4 {
            return Err(format!("png: unknown scanline filter {filter}"));
        }
        for i in 0..stride {
            let filt = raw[row_start + 1 + i];
            let left: u8 = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let up: u8 = prev_row[i];
            let up_left: u8 = if i >= bpp { prev_row[i - bpp] } else { 0 };
            let predictor: u8 = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                _ => paeth(i32::from(left), i32::from(up), i32::from(up_left)),
            };
            cur_row[i] = filt.wrapping_add(predictor);
        }
        out.extend_from_slice(&cur_row);
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    Ok(ImageU8 {
        w: width,
        h: height,
        c: channels,
        data: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
        let (pairs, remainder) = digits.as_chunks::<2>();
        assert!(remainder.is_empty(), "odd hex length");
        pairs
            .iter()
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).unwrap();
                let lo = (pair[1] as char).to_digit(16).unwrap();
                ((hi << 4) | lo) as u8
            })
            .collect()
    }

    // --- inflate fixtures (raw DEFLATE, produced by Python zlib) ---

    // Python: compressobj(level=6, wbits=-15) of b"" -> fixed Huffman.
    const EMPTY_FIXED_HEX: &str = "0300";
    // Python: compressobj(level=6, wbits=-15) of b"a"*1000 -> fixed.
    const A1000_FIXED_HEX: &str = "4b4c1c05a360140c770000";
    // Python: compressobj(level=1, wbits=-15) of the repeated sentence
    // below -> fixed Huffman.
    const TEXT_FIXED_HEX: &str = "0bc94855282ccd4cce56482aca2fcf5348cbaf50c82acd2d2856c82f4b2d5228014ae72456552aa4e4a7eb29848c2a1e0d8dd1b4319a53468b82d18271b49a18ad34475b05a36da4d116e368fb79b483305cba4b00";
    // Python: compressobj(level=6, wbits=-15) of the same sentence ->
    // dynamic Huffman.
    const TEXT_DYNAMIC_HEX: &str = "edcac71580201445c1565e055643030630fb11c554bdd6e1b9eb19d779adb9af4755c9ce45c12e0d798e9becf049fbc753f9dc6aac2de4c86432994c2693c9643299fc97fc02";
    // Python: compressobj(level=6, wbits=-15) of 10240 structured bytes
    // (byte i = (i//97 + i%251) & 0xff) -> dynamic Huffman.
    const STRUCTURED10K_HEX: &str = "b59a875f4e511cc67b5bca2a9455f61665efbdf7a6ecbdf7deb267d97b953dca2a345068a081420385060a0d3450b838ef47b7f7bebdf7de739e3fe1fb797ef7f79cef39574ba1ada3aba79fcfc0307f8182850a1b1917295accc4b4788992a54a9b9997295bae7c858a952a57a95aad7a8d9a16b56a5b5ad5a95baf7e83868d1a3769daac798b96ad5ab769dbae7d878e9d3a77e9daad7b8f9ebd7af7e9dbafff808183ac6d060f193a6cf88891a3c68c1d377ec2c44993a74c9d367dc6cc59b3e7cc9d377fc1c2458b972c5db67c85edca55abd7ac5db77ec3c64d9bb7d8d96fddb67dc7ce5dbbf7ecddb7ffc0c143878f1c75703c76fcc4c953a7cf9c3d77dec9f9c2c54b97afb8b85ebd76ddcdddc3f3c6cd5b5edeb7efdcf5f5f3bf77ff41406050f0c3478f43429f3c7d16161e11f9fcc5cba8e857afdfc4c4c6c5bf7df73e21f1c3c74f49c929a99fbf7c4d4bcfc8fcf6fd4796587079dca3c583cbe3f6110fcee7cefef98b75e0f2b825042e8f3b49055c4ba1069c7ed03580d30fba06700ddcdcb453064e3fe81ac0e9075d0db89efe3f70b69b4d009ced66130097cacd4dbbb4c0d96e360170b69b4d003cc75a675c65041c5765049c66d095eb2d4f705c9511705c951170b5dcdcb433091c5765049cd566e3f5594e705c9511705c951170f1dcdcb4cb091c5765041c51653cf0bf5f39f2ec82ab32022e8f5bb9de4480e3aa8c80e3aa8c800b9fd419068eab32024e3fe8bc3e5305c7551901c755190117c3cd4dbbfcc0c11aeee3cb76b3a91e602cc01a6e670fd6f0a46459dcdcb48b06076bb89b3baeca0878ee1e671e3858c36362a9075db9ded4818335dcc9195765045ca392d2060ed6f0b070a69b8dd767041cace10e8e600d57684bbf5696183858c303026155a604ffbfd6416717b086a7a5530cba72bde50d0ed6702f6f5c9511f03c0c854de0600d4f4864b4d9787dc603076bb88b2b58c34d4ca55c3ac90a1cace151d1802ae383fff9caa14f08600d3730a47a3f11030ed6f090505c951170c1831bcbc0c11a9e954d3fe839fb4c001cace17efe580de7c0c5dd4150040ed6f09454b69b4de500636d03d6700f4fb0869b99cb7c3f110f0ed6f0b8785c9511f05c3dce3e70b0861b19b37a21550b0ed6f088485c9511704d4a4a1d3858c37574617f7729c1c11a1e140cd6704b2bc9b78c5203076b7846a6cc41ff0d";

    fn sentence() -> Vec<u8> {
        let phrase = b"The quick brown fox jumps over the lazy dog. ";
        let mut v = Vec::with_capacity(phrase.len() * 80);
        for _ in 0..80 {
            v.extend_from_slice(phrase);
        }
        v
    }

    #[test]
    fn inflate_empty_fixed() {
        assert_eq!(
            inflate(&hex_decode(EMPTY_FIXED_HEX)).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn inflate_a1000_fixed_backrefs() {
        let expected = vec![b'a'; 1000];
        assert_eq!(inflate(&hex_decode(A1000_FIXED_HEX)).unwrap(), expected);
    }

    #[test]
    fn inflate_repeated_text_fixed() {
        assert_eq!(inflate(&hex_decode(TEXT_FIXED_HEX)).unwrap(), sentence());
    }

    #[test]
    fn inflate_repeated_text_dynamic() {
        assert_eq!(inflate(&hex_decode(TEXT_DYNAMIC_HEX)).unwrap(), sentence());
    }

    #[test]
    fn inflate_structured_10k_dynamic() {
        let expected: Vec<u8> = (0..10240usize)
            .map(|i| ((i / 97 + i % 251) & 0xff) as u8)
            .collect();
        assert_eq!(inflate(&hex_decode(STRUCTURED10K_HEX)).unwrap(), expected);
    }

    #[test]
    fn inflate_handbuilt_stored_blocks() {
        // Two stored blocks built by hand: a non-final block holding
        // b"stored " followed by a final block holding b"block!".
        let mut data: Vec<u8> = Vec::new();
        for (final_block, payload) in [(false, &b"stored "[..]), (true, &b"block!"[..])] {
            data.push(if final_block { 0x01 } else { 0x00 }); // BFINAL in bit0, BTYPE=00
            let len = payload.len() as u16;
            data.extend_from_slice(&len.to_le_bytes());
            data.extend_from_slice(&(!len).to_le_bytes());
            data.extend_from_slice(payload);
        }
        assert_eq!(inflate(&data).unwrap(), b"stored block!".to_vec());
    }

    #[test]
    fn inflate_handbuilt_empty_stored() {
        // Single final stored block, LEN=0, NLEN=0xffff.
        assert_eq!(
            inflate(&[0x01, 0x00, 0x00, 0xFF, 0xFF]).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn inflate_stored_len_mismatch_err() {
        // LEN=3 but NLEN does not complement it.
        let data = [0x01u8, 3, 0, 0, 0, b'a', b'b', b'c'];
        assert!(inflate(&data).is_err());
    }

    #[test]
    fn inflate_reserved_block_type_err() {
        // Bit0 = BFINAL=1, bits1-2 = BTYPE=11 (reserved).
        assert!(inflate(&[0x07]).is_err());
        // BFINAL=0, BTYPE=11.
        assert!(inflate(&[0x06]).is_err());
    }

    #[test]
    fn inflate_truncated_err() {
        let full = hex_decode(A1000_FIXED_HEX);
        assert!(inflate(&full[..5]).is_err());
        assert!(inflate(&[]).is_err());
    }

    // --- PNG fixtures (built with Python struct + zlib + binascii) ---

    // 5x5 RGB gradient, scanline filters [0,1,2,3,4] on rows 0..5.
    const PNG_RGB_HEX: &str = "89504e470d0a1a0a0000000d4948445200000005000000050802000000020db1b2000000354944415478da636038c160b4853d6501dfb41ed11315328c5c3b6d8cdeb0c31113d7471b64c42ce25621f75e098e58c0c2ec70040057ee1bd8a915e1c50000000049454e44ae426082";
    const PNG_RGB_PIXELS_HEX: &str = "00c80032b40764a00e968c15c8781c0ab93c3ca5436e914aa07d51d2695814aa7846967f788286aa6e8ddc5a941e9bb45087bb8273c2b45fc9e64bd0288cf05a78f78c64febe5005f03c0c";
    // 4x3 grayscale, filters [1,4,2].
    const PNG_GRAY_HEX: &str = "89504e470d0a1a0a0000000d4948445200000004000000030800000000919ff11a000000144944415478da636417171767d100124c1a40000008c90161fc7c48150000000049454e44ae426082";
    const PNG_GRAY_PIXELS_HEX: &str = "071e354c2f465d74576e859c";
    // 3x3 RGBA, filters [3,4,0], zlib stream split over two IDAT chunks.
    const PNG_RGBA_HEX: &str = "89504e470d0a1a0a0000000d49484452000000030000000308060000005628b5bf000000174944415478da6366609df63f40dcbbb042d13b93852b8ae139978853fb04b70000001749444154dc47106610d939ed6ccad94bfbb63ce45b0f00f4a70efa29dec9210000000049454e44ae426082";
    const PNG_RGBA_PIXELS_HEX: &str =
        "000596ff501996f0a02d96e10a5f96e65a73b4d7aa87d2c814b996cd64cdd2beb4e10eaf";

    #[test]
    fn png_rgb_all_filters() {
        let img = read_png(&hex_decode(PNG_RGB_HEX)).unwrap();
        assert_eq!((img.w, img.h, img.c), (5, 5, 3));
        assert_eq!(img.data, hex_decode(PNG_RGB_PIXELS_HEX));
    }

    #[test]
    fn png_gray() {
        let img = read_png(&hex_decode(PNG_GRAY_HEX)).unwrap();
        assert_eq!((img.w, img.h, img.c), (4, 3, 1));
        assert_eq!(img.data, hex_decode(PNG_GRAY_PIXELS_HEX));
    }

    #[test]
    fn png_rgba_split_idat() {
        let img = read_png(&hex_decode(PNG_RGBA_HEX)).unwrap();
        assert_eq!((img.w, img.h, img.c), (3, 3, 4));
        assert_eq!(img.data, hex_decode(PNG_RGBA_PIXELS_HEX));
    }

    #[test]
    fn png_corrupt_crc_err() {
        let mut bytes = hex_decode(PNG_RGB_HEX);
        // IHDR CRC occupies bytes 29..33 (signature 8 + length/type 8
        // + IHDR data 13). Flip a CRC byte.
        bytes[29] ^= 0xFF;
        let err = read_png(&bytes).unwrap_err();
        assert!(err.contains("CRC"), "unexpected error: {err}");
    }

    #[test]
    fn png_truncated_idat_err() {
        let mut bytes = hex_decode(PNG_RGB_HEX);
        // Find the IDAT chunk type and cut inside its data.
        let idat_pos = bytes
            .windows(4)
            .position(|w| w == b"IDAT")
            .expect("fixture must contain IDAT");
        bytes.truncate(idat_pos + 2);
        assert!(read_png(&bytes).is_err());
    }

    #[test]
    fn png_bad_signature_err() {
        let mut bytes = hex_decode(PNG_GRAY_HEX);
        bytes[0] = 0;
        assert!(read_png(&bytes).is_err());
    }

    #[test]
    fn png_unsupported_bitdepth_err() {
        let mut bytes = hex_decode(PNG_GRAY_HEX);
        // IHDR data starts at byte 16; bit depth is data[8] -> byte 24.
        bytes[24] = 16;
        // Repair the IHDR CRC so only the bit-depth check can fail.
        let crc = crc32(&bytes[12..29]);
        bytes[29..33].copy_from_slice(&crc.to_be_bytes());
        let err = read_png(&bytes).unwrap_err();
        assert!(err.contains("bit depth"), "unexpected error: {err}");
    }

    #[test]
    fn png_interlaced_err() {
        let mut bytes = hex_decode(PNG_GRAY_HEX);
        // Interlace byte is IHDR data[12] -> byte 28.
        bytes[28] = 1;
        let crc = crc32(&bytes[12..29]);
        bytes[29..33].copy_from_slice(&crc.to_be_bytes());
        let err = read_png(&bytes).unwrap_err();
        assert!(err.contains("interlac"), "unexpected error: {err}");
    }
}
