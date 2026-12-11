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
/// scanlines. Chunk CRCs are IEEE CRC-32.
///
/// Channel handling (panic-free): `c == 2` → gray using the first channel;
/// `c == 0` → gray black; `c >= 5` → RGB using the first three channels.
/// Short `data` is zero-padded.
pub fn write_png(img: &ImageU8) -> Vec<u8> {
    let (color_type, eff_c): (u8, usize) = match img.c {
        0..=2 => (0, 1),
        3 => (2, 3),
        4 => (6, 4),
        _ => (2, 3), // c >= 5
    };

    // Raw scanlines: filter byte 0 + pixel bytes per row.
    let mut raw: Vec<u8> = Vec::new();
    for y in 0..img.h {
        raw.push(0u8);
        for x in 0..img.w {
            if img.c == 0 {
                raw.resize(raw.len() + eff_c, 0);
            } else if img.c == 1 || img.c == 2 {
                raw.push(px(img, (y * img.w + x) * img.c));
            } else if img.c == 3 || img.c >= 5 {
                let base = (y * img.w + x) * img.c;
                raw.push(px(img, base));
                raw.push(px(img, base + 1));
                raw.push(px(img, base + 2));
            } else {
                // c == 4
                let base = (y * img.w + x) * img.c;
                raw.push(px(img, base));
                raw.push(px(img, base + 1));
                raw.push(px(img, base + 2));
                raw.push(px(img, base + 3));
            }
        }
    }

    // zlib stream: header 0x78 0x01, STORED blocks, Adler-32 (big-endian).
    let mut zlib: Vec<u8> = Vec::new();
    zlib.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        // One final empty stored block.
        zlib.push(0x01);
        zlib.extend_from_slice(&0u16.to_le_bytes());
        zlib.extend_from_slice(&0u16.to_le_bytes()); // NLEN = !0
    } else {
        let mut offset = 0usize;
        while offset < raw.len() {
            let take = std::cmp::min(65535, raw.len() - offset);
            let is_final = offset + take >= raw.len();
            zlib.push(if is_final { 0x01 } else { 0x00 });
            let len = take as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw[offset..offset + take]);
            offset += take;
        }
    }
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

    /// Tiny stored-block parser: verifies the zlib stream decodes (as stored
    /// blocks) to `expected_raw`, and that its Adler-32 trailer matches.
    fn assert_stored_zlib(idat: &[u8], expected_raw: &[u8]) {
        assert!(idat.len() >= 2 + 5 + 4);
        assert_eq!(idat[0], 0x78);
        assert_eq!(idat[1], 0x01);
        assert_eq!(
            ((idat[0] as u32) << 8 | idat[1] as u32) % 31,
            0,
            "zlib header check bits"
        );
        let mut pos = 2usize;
        let mut raw: Vec<u8> = Vec::new();
        loop {
            assert!(pos + 5 <= idat.len(), "truncated stored block header");
            let header = idat[pos];
            let is_final = header & 1 == 1;
            let btype = (header >> 1) & 0b11;
            assert_eq!(btype, 0, "stored block BTYPE=00");
            assert_eq!(header >> 3, 0, "padding bits zero");
            let len = u16::from_le_bytes([idat[pos + 1], idat[pos + 2]]);
            let nlen = u16::from_le_bytes([idat[pos + 3], idat[pos + 4]]);
            assert_eq!(nlen, !len, "NLEN is one's complement of LEN");
            pos += 5;
            assert!(pos + len as usize <= idat.len(), "truncated block body");
            raw.extend_from_slice(&idat[pos..pos + len as usize]);
            pos += len as usize;
            if is_final {
                break;
            }
        }
        assert_eq!(raw, expected_raw, "stored blocks decode to scanlines");
        assert_eq!(pos + 4, idat.len(), "only Adler-32 trailer remains");
        let stored_adler = u32::from_be_bytes(idat[pos..pos + 4].try_into().unwrap());
        assert_eq!(stored_adler, adler32(expected_raw));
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
    fn png_structure_and_stored_decode_rgb() {
        let im = img(3, 2, 3, (0u8..18).collect());
        let png = write_png(&im);
        let ((w, h, depth, ctype), idat) = parse_png(&png);
        assert_eq!((w, h, depth, ctype), (3, 2, 8, 2));
        assert_stored_zlib(&idat, &expected_scanlines(&im));
    }

    #[test]
    fn png_gray_and_rgba_color_types() {
        let gray = img(4, 1, 1, vec![5, 6, 7, 8]);
        let ((w, h, _, ctype), idat) = parse_png(&write_png(&gray));
        assert_eq!((w, h, ctype), (4, 1, 0));
        assert_stored_zlib(&idat, &expected_scanlines(&gray));

        let rgba = img(2, 1, 4, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let ((w, h, _, ctype), idat) = parse_png(&write_png(&rgba));
        assert_eq!((w, h, ctype), (2, 1, 6));
        assert_stored_zlib(&idat, &expected_scanlines(&rgba));
    }

    #[test]
    fn png_multi_block_stored() {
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
        assert_stored_zlib(&idat, &expected_scanlines(&im));
    }
}
