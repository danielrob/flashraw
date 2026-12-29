//! Fujifilm compressed RAF codec (lossless and lossy; X-Trans and Bayer).
//!
//! The payload is a 16-byte header, a table of stripe sizes, (lossy only) one table of
//! quantisation bases per stripe, and the entropy-coded stripes. A stripe is a vertical band
//! of up to 768 columns that is an independent bit stream. Inside a stripe the sensor is cut
//! into lines of 6 rows; the samples of a line are regrouped into colour rows (3 red, 6 green,
//! 3 blue), which are coded in six passes of two rows each with an adaptive Golomb-Rice coder
//! whose context is a quantised gradient of the neighbouring samples.
//!
//! Layout used here: one small arena per stripe holds, for each colour, the two rows that
//! precede the current line followed by the rows of the line itself (so the neighbours of
//! a row are always the two rows just before it). Every row carries one guard sample on each
//! side. After a line the last two rows of each colour move to the front of its region.

use flashraw_core::{Error, Rect, Result, par};

/// Size of the stream header in bytes.
pub const HEADER_SIZE: usize = 16;

/// Parsed stream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FujiHeader {
    pub lossless: bool,
    /// X-Trans (raw type 16) or Bayer (raw type 0).
    pub xtrans: bool,
    pub bits: u32,
    pub height: u32,
    pub rounded_width: u32,
    pub width: u32,
    pub block_size: u32,
    pub blocks: u32,
    /// Number of 6-row lines.
    pub lines: u32,
}

const STRIPE_W: u32 = 768;
/// Most stripes accepted in one image (our own bound: 12,288 columns).
const MAX_STRIPES: u32 = 16;

fn be16(d: &[u8], at: usize) -> u32 {
    u32::from(u16::from_be_bytes([d[at], d[at + 1]]))
}

impl FujiHeader {
    /// Parse and validate the 16-byte header.
    pub fn parse(d: &[u8]) -> Result<Self> {
        if d.len() < HEADER_SIZE {
            return Err(Error::corrupt("truncated Fuji compressed header"));
        }
        let h = FujiHeader {
            lossless: d[2] == 1,
            xtrans: d[3] == 16,
            bits: u32::from(d[4]),
            height: be16(d, 5),
            rounded_width: be16(d, 7),
            width: be16(d, 9),
            block_size: be16(d, 11),
            blocks: u32::from(d[13]),
            lines: be16(d, 14),
        };
        // Extents are bounded by the 16-bit header fields themselves and by the stripe count
        // (at most `MAX_STRIPES` stripes of `STRIPE_W` columns, which also bounds `width`);
        // the size of the output buffer is limited by the caller before decoding.
        let ok = be16(d, 0) == 0x4953
            && d[2] <= 1
            && (d[3] == 0 || d[3] == 16)
            && matches!(h.bits, 12 | 14 | 16)
            && h.height >= 6
            && h.height % 6 == 0
            && h.block_size == STRIPE_W
            && h.width >= 0x300
            && h.width % 24 == 0
            && h.rounded_width >= STRIPE_W
            && h.rounded_width % STRIPE_W == 0
            && h.rounded_width.checked_sub(h.width).is_some_and(|d| d < STRIPE_W)
            && (1..=MAX_STRIPES).contains(&h.blocks)
            && h.blocks == h.rounded_width / STRIPE_W
            && h.lines >= 1
            && h.lines == h.height / 6;
        if ok { Ok(h) } else { Err(Error::corrupt("invalid Fuji compressed header")) }
    }

    /// Width in pixels of block `i` (the last block may be narrower).
    pub fn block_width(&self, i: u32) -> u32 {
        if i + 1 >= self.blocks { self.width.saturating_sub(self.block_size * i) } else { self.block_size }
    }
}

/// Colour (0 = red, 1 = green, 2 = blue) of every position of a 6x6 tile anchored at
/// the buffer origin.
pub type ColorTile = [[u8; 6]; 6];

/// A parsed compressed payload, ready to decode.
pub struct FujiCompressed<'a> {
    pub header: FujiHeader,
    data: &'a [u8],
    /// Entropy data of each stripe as (offset from the start of `data`, length), clamped to `data`.
    spans: Vec<(usize, usize)>,
    /// Quantisation base per line, one slice per stripe (lossy streams only).
    qbase: Vec<&'a [u8]>,
}

const fn ceil16(n: usize) -> usize {
    (n + 15) & !15
}

impl<'a> FujiCompressed<'a> {
    /// `data` starts at the stream header.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let header = FujiHeader::parse(data)?;
        let body = &data[HEADER_SIZE..];
        let n = header.blocks as usize;
        if body.len() < 4 * n {
            return Err(Error::corrupt("truncated Fuji block size table"));
        }
        let sizes: Vec<u64> =
            body[..4 * n].chunks_exact(4).map(|c| u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]]))).collect();
        let table_end = ceil16(4 * n);
        let lines = header.lines as usize;
        let mut qbase = Vec::new();
        let mut start = table_end as u64;
        if !header.lossless {
            let pitch = ceil16(lines);
            for b in 0..n {
                let from = table_end + b * pitch;
                match body.get(from..from + lines) {
                    Some(t) => qbase.push(t),
                    None => return Err(Error::corrupt("truncated Fuji lossy quantisation table")),
                }
            }
            start += (n * pitch) as u64;
        }
        let len = body.len() as u64;
        let mut spans = Vec::with_capacity(n);
        for size in sizes {
            let s = start.min(len);
            let e = start.saturating_add(size).min(len);
            spans.push((HEADER_SIZE + s as usize, (e - s) as usize));
            start = start.saturating_add(size);
        }
        Ok(FujiCompressed { header, data, spans, qbase })
    }

    /// Byte ranges (offset from `base`, length) of each block's entropy data.
    pub fn block_ranges(&self, base: &'a [u8]) -> Vec<(usize, usize)> {
        // `base` is the buffer given to `new`; offsets are relative to its first byte.
        let _ = base;
        self.spans.clone()
    }

    /// Decode the whole image into `out` (`width * height`, row-major).
    pub fn decode(&self, out: &mut [u16], width: u32, height: u32, colors: &ColorTile, parallel: bool) -> Result<()> {
        if width != self.header.width || height != self.header.height {
            return Err(Error::InvalidArgument("Fuji compressed output size does not match the stream".into()));
        }
        self.decode_region(out, Rect { x: 0, y: 0, width, height }, colors, parallel)
    }

    /// Decode only `region` (image coordinates) into `out` (`region.width * region.height`).
    pub fn decode_region(&self, out: &mut [u16], region: Rect, colors: &ColorTile, parallel: bool) -> Result<()> {
        let hd = &self.header;
        let bad = || Error::InvalidArgument("Fuji compressed region outside the image or buffer too small".into());
        let (rw, rh) = (u64::from(region.width), u64::from(region.height));
        if (out.len() as u64) < rw * rh
            || u64::from(region.x) + rw > u64::from(hd.width)
            || u64::from(region.y) + rh > u64::from(hd.height)
        {
            return Err(bad());
        }
        if rw == 0 || rh == 0 {
            return Ok(());
        }
        let lw = line_width(hd.xtrans);
        let map = GatherMap::new(colors, hd.xtrans, lw);
        let need_lines = (hd.lines as usize).min((region.y as usize + region.height as usize).div_ceil(6));
        let grid = par::GridWriter::new(
            out,
            region.width,
            region.height,
            1,
            (region.x, region.y),
            hd.block_size,
            hd.height,
            hd.width,
            hd.height,
        )
        .ok_or_else(bad)?;
        let failed = std::sync::atomic::AtomicBool::new(false);
        // Dispatch heaviest stripes first so faster cores pick up full-width stripes before
        // the narrower trailing block.
        let mut order: Vec<usize> = (0..hd.blocks as usize).collect();
        order.sort_by(|&a, &b| self.spans[b].1.cmp(&self.spans[a].1));
        par::for_each_item(order, parallel, |b| {
            let Some(mut tile) = grid.claim(b as u32, 0) else { return };
            let (off, len) = self.spans[b];
            let job = Stripe { hdr: hd, data: &self.data[off..off + len], q: self.qbase.get(b).copied() };
            if !job.run(need_lines, region.y as usize, &map, &mut tile) {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        // A stripe that stopped for a cancel looks like a failed one: say which it was.
        flashraw_core::cancel::check()?;
        if failed.into_inner() { Err(Error::corrupt("truncated Fuji compressed block")) } else { Ok(()) }
    }
}

// ---------------------------------------------------------------------------------------------
// Geometry

const fn line_width(xtrans: bool) -> usize {
    if xtrans { 512 } else { 384 }
}

/// Rows kept per colour: two history rows plus the rows of one line.
const SLOTS_R: usize = 5;
const SLOTS_G: usize = 8;
const SLOTS_B: usize = 5;
const TOTAL_SLOTS: usize = SLOTS_R + SLOTS_G + SLOTS_B;

/// Where each sample of a 6 x 768 band of the image lives in the arena.
struct GatherMap {
    at: Vec<u16>,
    /// For image row `r` of a line and column phase `c` (column mod 6): the arena index of the sample
    /// at column `c`; columns `c + 6g` follow at steps of `step * g`.
    phase: [[usize; 6]; 6],
}

impl GatherMap {
    fn new(tile: &ColorTile, xtrans: bool, lw: usize) -> Self {
        const FOLD: [usize; 6] = [0, 1, 1, 2, 3, 3];
        let rs = lw + 2;
        let base = [0usize, SLOTS_R * rs, (SLOTS_R + SLOTS_G) * rs];
        let mut at = Vec::with_capacity(6 * STRIPE_W as usize);
        for (r, trow) in tile.iter().enumerate() {
            for p in 0..STRIPE_W as usize {
                let (class, row) = match trow[p % 6] {
                    0 => (0, r / 2),
                    2 => (2, r / 2),
                    _ => (1, r),
                };
                let i = if xtrans { 4 * (p / 6) + FOLD[p % 6] } else { p / 2 };
                at.push((base[class] + (row + 2) * rs + 1 + i) as u16);
            }
        }
        let mut phase = [[0usize; 6]; 6];
        for r in 0..6 {
            for (c, ph) in phase[r].iter_mut().enumerate() {
                *ph = usize::from(at[r * STRIPE_W as usize + c]);
            }
        }
        GatherMap { at, phase }
    }
}

// ---------------------------------------------------------------------------------------------
// Bit input

/// MSB-first reader over one stripe; bits past the end read as zero.
#[derive(Clone, Copy)]
struct Bits<'a> {
    data: &'a [u8],
    /// Next byte to load (may run past the end: virtual zero bytes).
    pos: usize,
    /// Left-aligned bit cache.
    cache: u64,
    /// Whole bits of `cache` that count as loaded.
    have: u32,
    /// Set when a run of zeros left the data far behind.
    lost: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0, cache: 0, have: 0, lost: false }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if let Some(c) = self.data.get(self.pos..).and_then(<[u8]>::first_chunk::<8>) {
            let w = u64::from_be_bytes(*c);
            self.cache |= w >> self.have;
            self.pos += ((63 - self.have) >> 3) as usize;
            self.have |= 56;
        } else {
            *self = self.refilled_tail();
        }
    }

    /// End-of-data refill. Takes and returns the reader by value so that a reader held in
    /// locals stays in registers in the hot loops.
    #[cold]
    #[inline(never)]
    fn refilled_tail(mut self) -> Self {
        while self.have < 56 {
            let b = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.cache |= u64::from(b) << (56 - self.have);
            self.have += 8;
        }
        self
    }

    /// Bits consumed since the start of the data.
    #[inline(always)]
    fn consumed(&self) -> u64 {
        self.pos as u64 * 8 - u64::from(self.have)
    }

    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        if self.have < 32 {
            self.refill();
        }
        let v = (self.cache >> 1 >> (63 - n)) as u32;
        self.cache <<= n;
        self.have -= n;
        v
    }

    /// Number of zero bits before the next one bit; the one bit is consumed.
    fn zeros(&mut self) -> u32 {
        let mut z = 0u32;
        loop {
            if self.have < 32 {
                self.refill();
            }
            let lz = self.cache.leading_zeros();
            if lz < self.have {
                self.cache <<= lz + 1;
                self.have -= lz + 1;
                return z + lz;
            }
            z += self.have;
            self.cache = 0;
            self.have = 0;
            if self.pos > self.data.len() + 8 {
                self.lost = true;
                return 1 << 20;
            }
        }
    }

    /// Decode one residual immediately after `refill()` (`have >= 56`): because `k <= 15` and
    /// `zfast <= 41`, `lz < zfast` implies `used = lz + k + 1 <= 56 <= have`, so only one
    /// comparison is needed.
    #[inline(always)]
    fn code_fresh(&mut self, k: u32, k1: u32, zfast: u32, t: &LineTables, m: usize) -> u32 {
        let lz = self.cache.leading_zeros();
        if lz < zfast {
            let used = lz + k1;
            let top = (self.cache >> (64 - used)) as u32;
            self.cache <<= used;
            self.have -= used;
            lz.wrapping_sub(1).wrapping_shl(k).wrapping_add(top)
        } else {
            let (next, v) = self.code_refill_or_slow(k, t, m);
            *self = next;
            v
        }
    }

    /// Decode a subsequent residual from the already-refilled `cache` register.
    #[inline(always)]
    fn code_buffered(&mut self, k: u32, k1: u32, zfast: u32, t: &LineTables, m: usize) -> u32 {
        let lz = self.cache.leading_zeros();
        let used = lz + k1;
        if lz < zfast && used <= self.have {
            let top = (self.cache >> (64 - used)) as u32;
            self.cache <<= used;
            self.have -= used;
            lz.wrapping_sub(1).wrapping_shl(k).wrapping_add(top)
        } else {
            let (next, v) = self.code_refill_or_slow(k, t, m);
            *self = next;
            v
        }
    }

    /// One coded residual: unary prefix, then `k` low bits or, after a prefix of at least `zmax`
    /// zeros, a raw field of `rb` bits plus one.
    #[cfg(test)]
    fn code(&mut self, k: u32, zfast: u32, zmax: u32, rb: u32) -> u32 {
        self.refill();
        let lz = self.cache.leading_zeros();
        let used = lz + k + 1;
        if lz < zfast && used <= self.have {
            let top = (self.cache >> (64 - used)) as u32;
            self.cache <<= used;
            self.have -= used;
            lz.wrapping_sub(1).wrapping_shl(k).wrapping_add(top)
        } else {
            let z = self.zeros();
            if z < zmax { (z << k) | self.take(k) } else { self.take(rb) + 1 }
        }
    }

    #[cold]
    #[inline(never)]
    fn code_refill_or_slow(mut self, k: u32, t: &LineTables, m: usize) -> (Self, u32) {
        let qt = if m == 3 { &t.main_q } else { &t.flat_q[m] };
        // Always topped up to 56+ bits, so any prefix below FAST_ZEROS plus up to 15 more bits is present.
        self.refill();
        let lz = self.cache.leading_zeros();
        if lz < qt.zfast {
            let used = lz + k + 1;
            let top = (self.cache >> (64 - used)) as u32;
            self.cache <<= used;
            self.have -= used;
            return (self, lz.wrapping_sub(1).wrapping_shl(k).wrapping_add(top));
        }
        let z = self.zeros();
        let v = if z < qt.zmax { (z << k) | self.take(k) } else { self.take(qt.rb) + 1 };
        (self, v)
    }
}

// ---------------------------------------------------------------------------------------------
// Quantisation parameters and statistics

/// Level thresholds and escape geometry for one quantisation base.
/// Longest unary prefix handled without checking the number of buffered bits (40 + 1 + 15 = 56).
const FAST_ZEROS: u32 = 41;

const LOSSLESS_A3: i32 = 276;
const LOSSLESS_LEV1: [i8; 553] = {
    let mut t = [0i8; 553];
    let mut i = 0;
    while i < 553 {
        let d = i as i32 - LOSSLESS_A3;
        let pos = (d > 0) as i32 + (d >= 18) as i32 + (d >= 67) as i32 + (d >= 276) as i32;
        let neg = (d < 0) as i32 + (d <= -18) as i32 + (d <= -67) as i32 + (d <= -276) as i32;
        t[i] = (pos - neg) as i8;
        i += 1;
    }
    t
};
const LOSSLESS_LEV9: [i8; 553] = {
    let mut t = [0i8; 553];
    let mut i = 0;
    while i < 553 {
        t[i] = LOSSLESS_LEV1[i] * 9;
        i += 1;
    }
    t
};

/// Precomputed static 1-byte-stride lookup tables for lossy `q ∈ 0..=15` (`a3 <= 381`),
/// eliminating all per-line table construction and 8 KB heap allocations.
const STATIC_LOSSY_MAX_Q: usize = 15;
const STATIC_LOSSY_LEN: usize = 1024;
const STATIC_LOSSY_LEV1: [[i8; STATIC_LOSSY_LEN]; STATIC_LOSSY_MAX_Q + 1] = {
    let mut all = [[0i8; STATIC_LOSSY_LEN]; STATIC_LOSSY_MAX_Q + 1];
    let mut q = 0usize;
    while q <= STATIC_LOSSY_MAX_Q {
        let qi = q as i32;
        let (a0, a1, a2, a3) = (qi, 3 * qi + 18, 5 * qi + 67, 7 * qi + 276);
        let mut d = -a3;
        while d <= a3 {
            let pos = (d > a0) as i32 + (d >= a1) as i32 + (d >= a2) as i32 + (d >= a3) as i32;
            let neg = (d < -a0) as i32 + (d <= -a1) as i32 + (d <= -a2) as i32 + (d <= -a3) as i32;
            all[q][(d + a3) as usize] = (pos - neg) as i8;
            d += 1;
        }
        q += 1;
    }
    all
};
const STATIC_LOSSY_LEV9: [[i8; STATIC_LOSSY_LEN]; STATIC_LOSSY_MAX_Q + 1] = {
    let mut all = [[0i8; STATIC_LOSSY_LEN]; STATIC_LOSSY_MAX_Q + 1];
    let mut q = 0usize;
    while q <= STATIC_LOSSY_MAX_Q {
        let mut i = 0;
        while i < STATIC_LOSSY_LEN {
            all[q][i] = STATIC_LOSSY_LEV1[q][i] * 9;
            i += 1;
        }
        q += 1;
    }
    all
};

#[inline(always)]
fn lossless_grad(v1: i32, v2: i32) -> i32 {
    let i1 = (v1.clamp(-LOSSLESS_A3, LOSSLESS_A3) + LOSSLESS_A3) as usize;
    let i2 = (v2.clamp(-LOSSLESS_A3, LOSSLESS_A3) + LOSSLESS_A3) as usize;
    i32::from(LOSSLESS_LEV9[i1]) + i32::from(LOSSLESS_LEV1[i2])
}

#[derive(Clone, Copy)]
struct Quant {
    a0: i32,
    a1: i32,
    a2: i32,
    a3: i32,
    q: i32,
    step: i32,
    wrap: i32,
    lo: i32,
    hi: i32,
    /// Raw escape field width and the unary length that triggers it.
    rb: u32,
    zmax: u32,
    /// `zmax` capped so that the prefix and the low bits are always buffered.
    zfast: u32,
    /// Initial statistic sum.
    d0: u32,
}

impl Quant {
    const fn new(q: u32, bits: u32) -> Self {
        let m = (1i32 << bits) - 1;
        let q = q as i32;
        let (a0, a1, a2, a3) = (q, 3 * q + 18, 5 * q + 67, 7 * q + 276);
        let step = 2 * q + 1;
        let v = (m + 2 * q) / step + 1;
        let rb = if v <= 1 { 0 } else { 32 - (v as u32 - 1).leading_zeros() };
        let zmax = 4 * bits - rb - 1;
        let zfast = if zmax < FAST_ZEROS { zmax } else { FAST_ZEROS };
        let d0_raw = (v as u32 + 32) >> 6;
        let d0 = if d0_raw > 2 { d0_raw } else { 2 };
        Quant { a0, a1, a2, a3, q, step, wrap: v * step, lo: -q, hi: q + m, rb, zmax, zfast, d0 }
    }

    #[inline(always)]
    fn lev(&self, d: i32) -> i32 {
        let ad = d.abs();
        let mag =
            i32::from(ad > self.a0) + i32::from(ad >= self.a1) + i32::from(ad >= self.a2) + i32::from(ad >= self.a3);
        let s = d >> 31;
        (mag ^ s) - s
    }
}

/// Rice parameter of a window: the smallest `k` (0..=15) with `(n << k) >= max(sum, 1)`.
#[inline(always)]
fn rice_param(sum: u32, n: u32) -> u32 {
    let diff = n.leading_zeros().saturating_sub(sum.leading_zeros());
    let k = diff + u32::from((n << diff) < sum);
    k.min(15)
}

#[cold]
#[inline(never)]
fn rice_param_cold(sum: u32, n: u32) -> u32 {
    rice_param(sum, n)
}

/// Statistics of one (parity, pass set) group: 41 main contexts then 3 x 5 flat-area contexts.
const MAIN_CTX: usize = 41;
const GROUP_LEN: usize = 64;

/// Adaptive Rice statistic in 8 bytes (one base pointer per `Group`, zero bit-packing).
/// Stores `k1 = k + 1` in the unused padding byte so `used = lz + k1` finishes in 1 cycle
/// after `clz`, keeping `cache <<= used` to a 3-cycle loop-carried chain.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stat {
    sum: u32,
    n: u8,
    k: u8,
    k1: u8,
    _pad: u8,
}

impl Stat {
    #[inline(always)]
    fn fresh(d0: u32) -> Self {
        let k = rice_param(d0, 1) as u8;
        Stat { sum: d0, n: 1, k, k1: k + 1, _pad: 0 }
    }
}

type Group = [Stat; GROUP_LEN];

/// Tables in force for a line: the main table and the three of flat areas.
struct LineTables<'t> {
    main_q: Quant,
    flat_q: [Quant; 3],
    zfast_min: u32,
    /// Activity up to which a flat-area table is used (`-1` when the main base is too small).
    flat_max: i32,
    maxv: i32,
    lev1: &'t [i8; STATIC_LOSSY_LEN],
    lev9: &'t [i8; STATIC_LOSSY_LEN],
}

impl LineTables<'_> {
    #[inline(always)]
    fn main_grad<const USE_TAB: bool>(&self, v1: i32, v2: i32) -> i32 {
        if USE_TAB {
            let a3 = self.main_q.a3;
            let i1 = (v1.max(-a3).min(a3) + a3) as usize & (STATIC_LOSSY_LEN - 1);
            let i2 = (v2.max(-a3).min(a3) + a3) as usize & (STATIC_LOSSY_LEN - 1);
            i32::from(self.lev9[i1]) + i32::from(self.lev1[i2])
        } else {
            9 * self.main_q.lev(v1) + self.main_q.lev(v2)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sample coding

#[inline(always)]
fn decode_and_update<const FRESH: bool>(br: &mut Bits, grp: &mut Group, idx: usize, t: &LineTables, m: usize) -> u32 {
    let st = &mut grp[idx & 63];
    let k = u32::from(st.k);
    let k1 = u32::from(st.k1);
    let old_sum = st.sum;
    let old_n = u32::from(st.n);
    let halve = u32::from(old_n == 64);
    let n = (old_n >> halve) + 1;
    let hi = n << k;
    let lo = hi >> 1;
    let k_up = (k + 1).min(15);
    let k_dn = k.saturating_sub(1);
    st.n = n as u8;

    let code = if FRESH { br.code_fresh(k, k1, t.zfast_min, t, m) } else { br.code_buffered(k, k1, t.zfast_min, t, m) };

    let sum = old_sum.wrapping_add((code + 1) >> 1) >> halve;
    let new_k = if sum <= (hi << 1) {
        let nk = if sum > hi { k_up } else { k };
        if sum <= lo { k_dn } else { nk }
    } else {
        rice_param_cold(sum, n)
    };
    st.sum = sum;
    st.k = new_k as u8;
    st.k1 = (new_k + 1) as u8;
    code
}

/// Code one sample given its prediction and context inputs.
#[inline(always)]
fn sample<const LOSSY: bool, const USE_TAB: bool, const FRESH: bool>(
    br: &mut Bits,
    grp: &mut Group,
    t: &LineTables,
    interp: i32,
    v1: i32,
    v2: i32,
    flat: i32,
) -> u16 {
    if !LOSSY {
        let grad = lossless_grad(v1, v2);
        let code = decode_and_update::<FRESH>(br, grp, grad.unsigned_abs() as usize, t, 3);
        let r = ((code >> 1) as i32) ^ -((code & 1) as i32);
        let sg = grad >> 31;
        let delta = (r ^ sg) - sg;
        let v = interp.wrapping_add(delta);
        return if (v as u32) <= t.maxv as u32 { v as u16 } else { wrapped_m(v, t, 3) };
    }

    if flat > t.flat_max {
        let grad = t.main_grad::<USE_TAB>(v1, v2);
        let code = decode_and_update::<FRESH>(br, grp, grad.unsigned_abs() as usize, t, 3);
        let r = ((code >> 1) as i32) ^ -((code & 1) as i32);
        let sg = grad >> 31;
        let delta = ((r ^ sg) - sg).wrapping_mul(t.main_q.step);
        let v = interp.wrapping_add(delta);
        if (v as u32) <= t.maxv as u32 { v as u16 } else { wrapped_m(v, t, 3) }
    } else {
        let m = (flat - 5).max(0) as usize;
        let mi = m as i32;
        let l1 = i32::from(v1 > mi) - i32::from(v1 < -mi);
        let l2 = i32::from(v2 > mi) - i32::from(v2 < -mi);
        let grad = 3 * l1 + l2;
        let idx = 41 + 5 * m + grad.unsigned_abs() as usize;
        let code = decode_and_update::<FRESH>(br, grp, idx, t, m);
        let r = ((code >> 1) as i32) ^ -((code & 1) as i32);
        let sg = grad >> 31;
        let delta = ((r ^ sg) - sg).wrapping_mul(2 * mi + 1);
        let v = interp.wrapping_add(delta);
        if (v as u32) <= t.maxv as u32 { v as u16 } else { wrapped_m(v, t, m) }
    }
}

/// Fold a reconstructed value outside `0..=maxv` back into range (at most one wrap, then clamp).
#[cold]
#[inline(never)]
fn wrapped_m(v: i32, t: &LineTables, m: usize) -> u16 {
    let qt = if m == 3 { &t.main_q } else { &t.flat_q[m] };
    let v = if v < qt.lo {
        v + qt.wrap
    } else if v > qt.hi {
        v - qt.wrap
    } else {
        v
    };
    v.clamp(0, t.maxv) as u16
}

/// The three rows a pass works on for row `j` of a colour region: the two before, and the one being coded.
#[inline(always)]
fn rows3_of<const RS: usize, const RS3: usize>(region: &mut [u16], j: usize) -> &mut [u16; RS3] {
    let r: &mut [u16; RS3] = (&mut region[j * RS..j * RS + RS3]).try_into().unwrap();
    // Guards: the neighbours of the row's ends are the ends of the row above.
    r[2 * RS] = r[RS + 1];
    r[3 * RS - 1] = r[2 * RS - 2];
    r
}

#[inline(always)]
fn even_interp<const RS: usize, const RS3: usize>(r: &[u16; RS3], p: usize) -> u16 {
    let above = i32::from(r[RS + p]);
    let above_left = i32::from(r[RS + p - 1]);
    let above_right = i32::from(r[RS + p + 1]);
    let two_above = i32::from(r[p]);
    let (dev_left, dev_two, dev_right) =
        ((above_left - above).abs(), (two_above - above).abs(), (above_right - above).abs());
    // Drop the neighbour that deviates most from `above` (ties drop `two_above`); selects, not branches.
    let drop_left = (dev_left > dev_two) & (dev_left > dev_right);
    let drop_right = (dev_right > dev_left) & (dev_right > dev_two);
    let mut dropped = two_above;
    dropped = if drop_right { above_right } else { dropped };
    dropped = if drop_left { above_left } else { dropped };
    ((two_above + above_left + above_right - dropped + 2 * above) >> 2) as u16
}

/// Prediction and contexts of an even position from the two rows above (storage index `p`).
#[inline(always)]
fn even_inputs<const RS: usize, const RS3: usize>(r: &[u16; RS3], p: usize) -> (i32, i32, i32, i32) {
    let above = i32::from(r[RS + p]);
    let above_left = i32::from(r[RS + p - 1]);
    let above_right = i32::from(r[RS + p + 1]);
    let two_above = i32::from(r[p]);
    let (dev_left, dev_two, dev_right) =
        ((above_left - above).abs(), (two_above - above).abs(), (above_right - above).abs());
    let drop_left = (dev_left > dev_two) & (dev_left > dev_right);
    let drop_right = (dev_right > dev_left) & (dev_right > dev_two);
    let mut dropped = two_above;
    dropped = if drop_right { above_right } else { dropped };
    dropped = if drop_left { above_left } else { dropped };
    (
        (two_above + above_left + above_right - dropped + 2 * above) >> 2,
        above - two_above,
        above_left - above,
        dev_two + dev_left,
    )
}

/// Decode an odd position from the row above and its neighbours in the row being coded.
#[inline(always)]
fn odd_step<const LOSSY: bool, const USE_TAB: bool, const FRESH: bool, const RS: usize, const RS3: usize>(
    br: &mut Bits,
    grp: &mut Group,
    t: &LineTables,
    r: &mut [u16; RS3],
    s: usize,
) {
    let p = 2 * s - 6;
    let above = i32::from(r[RS + p]);
    let above_left = i32::from(r[RS + p - 1]);
    let above_right = i32::from(r[RS + p + 1]);
    let left = i32::from(r[2 * RS + p - 1]);
    let right = i32::from(r[2 * RS + p + 1]);
    let (x, y) = (above - above_left, above - above_right);
    // `above` is a strict local extremum of its row neighbourhood when x and y are non-zero with equal signs.
    let ext = ((x ^ y) >= 0) & (x != 0) & (y != 0);
    let interp = if ext { (left + right + 2 * above) >> 2 } else { (left + right) >> 1 };
    let v2 = above_left - left;
    let flat = if LOSSY { x.abs() + v2.abs() } else { 0 };
    r[2 * RS + p] = sample::<LOSSY, USE_TAB, FRESH>(br, grp, t, interp, x, v2, flat);
}

/// Skip rules of X-Trans even positions.
const KEEP: u8 = 0;
const SKIP_ALL: u8 = 1;
const SKIP_EVEN_STEP: u8 = 2;
const SKIP_ODD_STEP: u8 = 3;

#[inline(always)]
fn fill_even_skipped<const SKIP: u8, const RS: usize, const RS3: usize>(r: &mut [u16; RS3]) {
    let half = RS / 2 - 1;
    match SKIP {
        SKIP_ALL => {
            for s in 0..half {
                let p = 2 * s + 1;
                r[2 * RS + p] = even_interp::<RS, RS3>(r, p);
            }
        }
        SKIP_EVEN_STEP => {
            let mut s = 0;
            while s < half {
                let p = 2 * s + 1;
                r[2 * RS + p] = even_interp::<RS, RS3>(r, p);
                s += 2;
            }
        }
        SKIP_ODD_STEP => {
            let mut s = 1;
            while s < half {
                let p = 2 * s + 1;
                r[2 * RS + p] = even_interp::<RS, RS3>(r, p);
                s += 2;
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn even_coded<const LOSSY: bool, const USE_TAB: bool, const FRESH: bool, const RS: usize, const RS3: usize>(
    br: &mut Bits,
    grp: &mut Group,
    t: &LineTables,
    r: &mut [u16; RS3],
    s: usize,
) {
    let p = 2 * s + 1;
    let (interp, v1, v2, flat) = even_inputs::<RS, RS3>(r, p);
    r[2 * RS + p] = sample::<LOSSY, USE_TAB, FRESH>(br, grp, t, interp, v1, v2, flat);
}

#[inline(always)]
const fn is_coded(skip: u8, is_odd_s: bool) -> bool {
    match skip {
        KEEP => true,
        SKIP_ALL => false,
        SKIP_EVEN_STEP => is_odd_s,
        _ => !is_odd_s,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_one<
    const LOSSY: bool,
    const USE_TAB: bool,
    const CA: bool,
    const CB: bool,
    const RS: usize,
    const RS3: usize,
>(
    br: &mut Bits,
    ge: &mut Group,
    go: &mut Group,
    t: &LineTables,
    a: &mut [u16; RS3],
    b: &mut [u16; RS3],
    s: usize,
) {
    br.refill();
    if CA && CB {
        even_coded::<LOSSY, USE_TAB, true, RS, RS3>(br, ge, t, a, s);
        even_coded::<LOSSY, USE_TAB, false, RS, RS3>(br, ge, t, b, s);
        br.refill();
        odd_step::<LOSSY, USE_TAB, true, RS, RS3>(br, go, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, b, s);
    } else if CA {
        even_coded::<LOSSY, USE_TAB, true, RS, RS3>(br, ge, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, b, s);
    } else if CB {
        even_coded::<LOSSY, USE_TAB, true, RS, RS3>(br, ge, t, b, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, b, s);
    } else {
        odd_step::<LOSSY, USE_TAB, true, RS, RS3>(br, go, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(br, go, t, b, s);
    }
}

/// One pass: rows `a` then `b` at every position, odd positions trailing the even ones by 4 steps.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn pass<const LOSSY: bool, const USE_TAB: bool, const SA: u8, const SB: u8, const RS: usize, const RS3: usize>(
    br_io: &mut Bits,
    ge: &mut Group,
    go: &mut Group,
    t: &LineTables,
    a: &mut [u16; RS3],
    b: &mut [u16; RS3],
) {
    fill_even_skipped::<SA, RS, RS3>(a);
    fill_even_skipped::<SB, RS, RS3>(b);

    let mut br = *br_io;
    let half = RS / 2 - 1;
    let mut s = 0usize;
    while s < 4 {
        br.refill();
        if is_coded(SA, false) {
            even_coded::<LOSSY, USE_TAB, true, RS, RS3>(&mut br, ge, t, a, s);
            if is_coded(SB, false) {
                even_coded::<LOSSY, USE_TAB, false, RS, RS3>(&mut br, ge, t, b, s);
            }
        } else if is_coded(SB, false) {
            even_coded::<LOSSY, USE_TAB, true, RS, RS3>(&mut br, ge, t, b, s);
        }
        br.refill();
        if is_coded(SA, true) {
            even_coded::<LOSSY, USE_TAB, true, RS, RS3>(&mut br, ge, t, a, s + 1);
            if is_coded(SB, true) {
                even_coded::<LOSSY, USE_TAB, false, RS, RS3>(&mut br, ge, t, b, s + 1);
            }
        } else if is_coded(SB, true) {
            even_coded::<LOSSY, USE_TAB, true, RS, RS3>(&mut br, ge, t, b, s + 1);
        }
        s += 2;
    }
    if SA <= SKIP_ALL && SB <= SKIP_ALL {
        for s in 4..half {
            match (SA == KEEP, SB == KEEP) {
                (true, true) => step_one::<LOSSY, USE_TAB, true, true, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (true, false) => step_one::<LOSSY, USE_TAB, true, false, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (false, true) => step_one::<LOSSY, USE_TAB, false, true, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (false, false) => step_one::<LOSSY, USE_TAB, false, false, RS, RS3>(&mut br, ge, go, t, a, b, s),
            }
        }
    } else {
        let mut s = 4usize;
        while s < half {
            match (is_coded(SA, false), is_coded(SB, false)) {
                (true, true) => step_one::<LOSSY, USE_TAB, true, true, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (true, false) => step_one::<LOSSY, USE_TAB, true, false, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (false, true) => step_one::<LOSSY, USE_TAB, false, true, RS, RS3>(&mut br, ge, go, t, a, b, s),
                (false, false) => step_one::<LOSSY, USE_TAB, false, false, RS, RS3>(&mut br, ge, go, t, a, b, s),
            }
            match (is_coded(SA, true), is_coded(SB, true)) {
                (true, true) => step_one::<LOSSY, USE_TAB, true, true, RS, RS3>(&mut br, ge, go, t, a, b, s + 1),
                (true, false) => step_one::<LOSSY, USE_TAB, true, false, RS, RS3>(&mut br, ge, go, t, a, b, s + 1),
                (false, true) => step_one::<LOSSY, USE_TAB, false, true, RS, RS3>(&mut br, ge, go, t, a, b, s + 1),
                (false, false) => step_one::<LOSSY, USE_TAB, false, false, RS, RS3>(&mut br, ge, go, t, a, b, s + 1),
            }
            s += 2;
        }
    }
    for s in half..half + 4 {
        br.refill();
        odd_step::<LOSSY, USE_TAB, true, RS, RS3>(&mut br, go, t, a, s);
        odd_step::<LOSSY, USE_TAB, false, RS, RS3>(&mut br, go, t, b, s);
    }
    *br_io = br;
}

// ---------------------------------------------------------------------------------------------
// Stripe decoding

struct Stripe<'s> {
    hdr: &'s FujiHeader,
    data: &'s [u8],
    q: Option<&'s [u8]>,
}

/// `[parity][pass set]` statistics, parity 0 = even positions.
type Groups = [[Group; 3]; 2];

impl Stripe<'_> {
    /// Decode the first `need` lines, writing the rows `row0..` of the tile; false if the data ran out.
    fn run(&self, need: usize, row0: usize, map: &GatherMap, tile: &mut par::TileMut<u16>) -> bool {
        match (self.hdr.xtrans, !self.hdr.lossless) {
            (false, false) => self.run_as::<false, false, 386, 1158>(need, row0, map, tile),
            (false, true) => self.run_as::<false, true, 386, 1158>(need, row0, map, tile),
            (true, false) => self.run_as::<true, false, 514, 1542>(need, row0, map, tile),
            (true, true) => self.run_as::<true, true, 514, 1542>(need, row0, map, tile),
        }
    }

    /// Picks the build of the decoding loop that suits the CPU.
    fn run_as<const XT: bool, const LOSSY: bool, const RS: usize, const RS3: usize>(
        &self,
        need: usize,
        row0: usize,
        map: &GatherMap,
        tile: &mut par::TileMut<u16>,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU features the function is compiled for were just detected.
            return unsafe { self.run_bmi::<XT, LOSSY, RS, RS3>(need, row0, map, tile) };
        }
        self.run_body::<XT, LOSSY, RS, RS3>(need, row0, map, tile)
    }

    /// The decoding loop compiled with single-instruction variable shifts and leading-zero count.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    unsafe fn run_bmi<const XT: bool, const LOSSY: bool, const RS: usize, const RS3: usize>(
        &self,
        need: usize,
        row0: usize,
        map: &GatherMap,
        tile: &mut par::TileMut<u16>,
    ) -> bool {
        self.run_body::<XT, LOSSY, RS, RS3>(need, row0, map, tile)
    }

    #[inline(always)]
    fn run_body<const XT: bool, const LOSSY: bool, const RS: usize, const RS3: usize>(
        &self,
        need: usize,
        row0: usize,
        map: &GatherMap,
        tile: &mut par::TileMut<u16>,
    ) -> bool {
        let bits = self.hdr.bits;
        let rs = RS;
        let maxv = (1i32 << bits) - 1;
        let limit = self.data.len() as u64 * 8 + 7;
        let (width, nrows) = tile.size();
        let skip_x = tile.skip_x as usize;

        let flat_q = [Quant::new(0, bits), Quant::new(1, bits), Quant::new(2, bits)];
        let qline = |line: usize| usize::from(self.q.and_then(|t| t.get(line).copied()).unwrap_or(0));

        let mut br = Bits::new(self.data);
        let mut groups: Groups = [[[Stat::fresh(flat_q[0].d0); GROUP_LEN]; 3]; 2];
        let mut arena = vec![0u16; TOTAL_SLOTS * rs];

        if LOSSY {
            for g in groups.iter_mut().flatten() {
                for (m, fq) in flat_q.iter().enumerate() {
                    let b = 41 + 5 * m;
                    g[b..b + 5].fill(Stat::fresh(fq.d0));
                }
            }
        }

        let mut prev_q = usize::MAX;
        let mut main_q = flat_q[0];
        let mut use_tab = false;
        let mut lev1_ref: &[i8; STATIC_LOSSY_LEN] = &STATIC_LOSSY_LEV1[0];
        let mut lev9_ref: &[i8; STATIC_LOSSY_LEN] = &STATIC_LOSSY_LEV9[0];
        for line in 0..need {
            // A stripe is the full image height: look for a cancel every few lines (6 rows each).
            if line % 8 == 0 && flashraw_core::cancel::is_cancelled() {
                return false;
            }
            if LOSSY {
                let q = qline(line);
                if prev_q != q {
                    main_q = Quant::new(q as u32, bits);
                    use_tab = q <= STATIC_LOSSY_MAX_Q;
                    if use_tab {
                        lev1_ref = &STATIC_LOSSY_LEV1[q];
                        lev9_ref = &STATIC_LOSSY_LEV9[q];
                    }
                    let s0 = Stat::fresh(main_q.d0);
                    for g in groups.iter_mut().flatten() {
                        g[..MAIN_CTX].fill(s0);
                    }
                    prev_q = q;
                }
            }
            let tabs = LineTables {
                main_q,
                flat_q,
                zfast_min: flat_q[0].zfast,
                flat_max: if LOSSY && main_q.q > 0 { 4 + main_q.q.min(3) } else { -1 },
                maxv,
                lev1: lev1_ref,
                lev9: lev9_ref,
            };
            if !LOSSY || main_q.q == 0 {
                code_line::<XT, false, false, RS, RS3>(&mut br, &mut groups, &mut arena, &tabs);
            } else if use_tab {
                code_line::<XT, true, true, RS, RS3>(&mut br, &mut groups, &mut arena, &tabs);
            } else {
                code_line::<XT, true, false, RS, RS3>(&mut br, &mut groups, &mut arena, &tabs);
            }
            if br.lost || br.consumed() > limit {
                return false;
            }
            let step = if XT { 4 } else { 3 };
            // Gather the six image rows of this line.
            for r in 0..6 {
                let y = line * 6 + r;
                if y < row0 || y - row0 >= nrows {
                    continue;
                }
                let dst = tile.row(y - row0);
                if skip_x == 0 && width % 6 == 0 {
                    // Whole stripe: each column phase reads one colour row at a fixed stride.
                    let rows = map.phase[r].map(|first| &arena[first..]);
                    for (group, six) in dst.chunks_exact_mut(6).enumerate() {
                        for (out, row) in six.iter_mut().zip(rows) {
                            *out = row[group * step];
                        }
                    }
                    continue;
                }
                let src = &map.at[r * STRIPE_W as usize + skip_x..r * STRIPE_W as usize + skip_x + width];
                for (o, &i) in dst.iter_mut().zip(src) {
                    *o = arena[usize::from(i)];
                }
            }
            // Carry the last two rows of each colour to the front.
            let (r, rest) = arena.split_at_mut(SLOTS_R * rs);
            let (g, b) = rest.split_at_mut(SLOTS_G * rs);
            r.copy_within((SLOTS_R - 2) * rs.., 0);
            g.copy_within((SLOTS_G - 2) * rs.., 0);
            b.copy_within((SLOTS_B - 2) * rs.., 0);
        }
        true
    }
}

/// The six passes of one line.
#[inline(always)]
fn code_line<const XT: bool, const LOSSY: bool, const USE_TAB: bool, const RS: usize, const RS3: usize>(
    br: &mut Bits,
    groups: &mut Groups,
    arena: &mut [u16],
    t: &LineTables,
) {
    let rs = RS;
    let (reg_r, rest) = arena.split_at_mut(SLOTS_R * rs);
    let (reg_g, reg_b) = rest.split_at_mut(SLOTS_G * rs);
    let [ge, go] = groups;

    macro_rules! one {
        ($g:expr, $sa:expr, $sb:expr, $a:expr, $b:expr) => {{
            let (a, b) = ($a, $b);
            let (ge, go) = (&mut ge[$g], &mut go[$g]);
            if XT {
                pass::<LOSSY, USE_TAB, $sa, $sb, RS, RS3>(br, ge, go, t, a, b);
            } else {
                pass::<LOSSY, USE_TAB, KEEP, KEEP, RS, RS3>(br, ge, go, t, a, b);
            }
        }};
    }
    one!(0, SKIP_ALL, KEEP, rows3_of::<RS, RS3>(reg_r, 0), rows3_of::<RS, RS3>(reg_g, 0));
    one!(1, KEEP, SKIP_ALL, rows3_of::<RS, RS3>(reg_g, 1), rows3_of::<RS, RS3>(reg_b, 0));
    one!(2, SKIP_EVEN_STEP, SKIP_ALL, rows3_of::<RS, RS3>(reg_r, 1), rows3_of::<RS, RS3>(reg_g, 2));
    one!(0, KEEP, SKIP_ODD_STEP, rows3_of::<RS, RS3>(reg_g, 3), rows3_of::<RS, RS3>(reg_b, 1));
    one!(1, SKIP_ODD_STEP, KEEP, rows3_of::<RS, RS3>(reg_r, 2), rows3_of::<RS, RS3>(reg_g, 4));
    one!(2, SKIP_ALL, SKIP_EVEN_STEP, rows3_of::<RS, RS3>(reg_g, 5), rows3_of::<RS, RS3>(reg_b, 2));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_bytes() -> Vec<u8> {
        // Lossless X-Trans, 14 bit, 792 x 12, two stripes, two lines.
        let mut h = vec![0x49, 0x53, 1, 16, 14];
        h.extend_from_slice(&12u16.to_be_bytes());
        h.extend_from_slice(&1536u16.to_be_bytes());
        h.extend_from_slice(&792u16.to_be_bytes());
        h.extend_from_slice(&0x300u16.to_be_bytes());
        h.push(2);
        h.extend_from_slice(&2u16.to_be_bytes());
        h
    }

    fn with(h: &[u8], at: usize, bytes: &[u8]) -> Vec<u8> {
        let mut v = h.to_vec();
        v[at..at + bytes.len()].copy_from_slice(bytes);
        v
    }

    #[test]
    fn header_accepts_a_valid_header() {
        let h = FujiHeader::parse(&header_bytes()).unwrap();
        assert!(h.lossless && h.xtrans);
        assert_eq!((h.bits, h.height, h.rounded_width, h.width), (14, 12, 1536, 792));
        assert_eq!((h.block_size, h.blocks, h.lines), (768, 2, 2));
        assert_eq!((h.block_width(0), h.block_width(1)), (768, 24));
    }

    #[test]
    fn header_rejects_each_violated_condition() {
        let good = header_bytes();
        let bad: Vec<(&str, Vec<u8>)> = vec![
            ("signature", with(&good, 0, &[0x49, 0x54])),
            ("lossless flag", with(&good, 2, &[2])),
            ("raw type", with(&good, 3, &[8])),
            ("bits", with(&good, 4, &[13])),
            ("height not a multiple of 6", with(&good, 5, &13u16.to_be_bytes())),
            ("height zero", with(&good, 5, &0u16.to_be_bytes())),
            ("height disagrees with the line count", with(&good, 5, &0x4008u16.to_be_bytes())),
            ("stripe width", with(&good, 11, &0x200u16.to_be_bytes())),
            ("width not a multiple of 24", with(&good, 9, &793u16.to_be_bytes())),
            ("width too small", with(&good, 9, &744u16.to_be_bytes())),
            ("width too large", with(&good, 9, &0x4218u16.to_be_bytes())),
            ("rounded width not a multiple of 768", with(&good, 7, &1500u16.to_be_bytes())),
            ("rounded width far above width", with(&good, 9, &768u16.to_be_bytes())),
            ("stripe count", with(&good, 13, &[3])),
            ("stripe count zero", with(&good, 13, &[0])),
            ("line count", with(&good, 14, &3u16.to_be_bytes())),
        ];
        for (what, d) in bad {
            let e = FujiHeader::parse(&d).expect_err(what);
            assert!(e.to_string().contains("invalid Fuji compressed header"), "{what}: {e}");
        }
        let e = FujiHeader::parse(&good[..15]).unwrap_err();
        assert!(e.to_string().contains("truncated Fuji compressed header"));
    }

    #[test]
    fn container_tables_and_clamped_ranges() {
        // Lossless, two stripes: sizes 5 and 100; only 8 payload bytes follow the 16-byte table area.
        let mut d = header_bytes();
        d.extend_from_slice(&5u32.to_be_bytes());
        d.extend_from_slice(&100u32.to_be_bytes());
        d.extend_from_slice(&[0; 8]);
        d.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let f = FujiCompressed::new(&d).unwrap();
        assert_eq!(f.block_ranges(&d), vec![(32, 5), (37, 3)]);
        // A stripe starting past the end is empty, at the end of the data.
        let mut d2 = header_bytes();
        d2.extend_from_slice(&40u32.to_be_bytes());
        d2.extend_from_slice(&7u32.to_be_bytes());
        d2.extend_from_slice(&[0; 8]);
        d2.extend_from_slice(&[9; 10]);
        let f = FujiCompressed::new(&d2).unwrap();
        assert_eq!(f.block_ranges(&d2), vec![(32, 10), (42, 0)]);
        // Too short for the size table.
        let e = FujiCompressed::new(&header_bytes()).err().unwrap();
        assert!(e.to_string().contains("truncated Fuji block size table"));
    }

    #[test]
    fn lossy_container_needs_every_quantisation_table() {
        let mut h = header_bytes();
        h[2] = 0;
        let mut d = h.clone();
        d.extend_from_slice(&[0; 8]);
        d.extend_from_slice(&[0; 8]);
        d.extend_from_slice(&[3; 16]);
        let e = FujiCompressed::new(&d).err().unwrap();
        assert!(e.to_string().contains("truncated Fuji lossy quantisation table"));
        d.extend_from_slice(&[4; 2]);
        let f = FujiCompressed::new(&d).unwrap();
        assert_eq!(f.qbase, vec![&[3u8, 3][..], &[4u8, 4][..]]);
        // Entropy data would start after both padded tables, i.e. past the end.
        assert_eq!(f.block_ranges(&d), vec![(d.len(), 0), (d.len(), 0)]);
    }

    #[test]
    fn quantisation_tables_follow_the_format() {
        for bits in [12u32, 14, 16] {
            let m = (1i64 << bits) - 1;
            for q in [0u32, 1, 3, 255] {
                let t = Quant::new(q, bits);
                let (qi, a1, a2, a3) = (q as i64, 3 * q as i64 + 18, 5 * q as i64 + 67, 7 * q as i64 + 276);
                // Thresholds strictly increase and stay below M + 1.
                assert!(qi < a1 && a1 < a2 && a2 < a3 && a3 < m + 1);
                let lev = |d: i64| -> i32 {
                    if d <= -a3 {
                        -4
                    } else if d <= -a2 {
                        -3
                    } else if d <= -a1 {
                        -2
                    } else if d < -qi {
                        -1
                    } else if d <= qi {
                        0
                    } else if d < a1 {
                        1
                    } else if d < a2 {
                        2
                    } else if d < a3 {
                        3
                    } else {
                        4
                    }
                };
                for d in (-m..=m).step_by(7).chain([
                    -a3,
                    -a3 + 1,
                    -a2,
                    -a1,
                    -qi,
                    -qi - 1,
                    0,
                    qi,
                    qi + 1,
                    a1 - 1,
                    a1,
                    a2 - 1,
                    a2,
                    a3 - 1,
                    a3,
                    m,
                ]) {
                    assert_eq!(t.lev(d as i32), lev(d), "bits {bits} q {q} d {d}");
                }
                let v = (m + 2 * qi) / (2 * qi + 1) + 1;
                assert_eq!(t.wrap as i64, v * (2 * qi + 1));
                assert!((1u64 << t.rb) >= v as u64 && (t.rb == 0 || (1u64 << (t.rb - 1)) < v as u64));
                assert_eq!(t.zmax, 4 * bits - t.rb - 1);
                assert_eq!(t.d0 as i64, ((v + 32) >> 6).max(2));
            }
        }
        // The worked example: lossless 14 bit.
        let t = Quant::new(0, 14);
        assert_eq!((t.wrap, t.rb, t.zmax, t.d0), (16384, 14, 41, 256));
        assert_eq!((t.lev(18), t.lev(-67), t.lev(276), t.lev(1), t.lev(0)), (2, -3, 4, 1, 0));
    }

    #[test]
    fn rice_parameter_matches_the_definition() {
        for n in 1u32..=64 {
            for sum in (0u32..5000).chain([1 << 15, (1 << 20) + 17, 1 << 26, (1 << 26) + 5, 1 << 28, u32::MAX >> 1]) {
                let mut k = 0;
                while k < 15 && (u64::from(n) << k) < u64::from(sum.max(1)) {
                    k += 1;
                }
                assert_eq!(rice_param(sum, n), k, "sum {sum} n {n}");
            }
        }
    }

    #[test]
    fn statistics_halve_at_64() {
        let mut g: Group = [Stat::fresh(256); GROUP_LEN];
        let q0 = Quant::new(0, 14);
        let tabs = LineTables {
            main_q: q0,
            flat_q: [q0, Quant::new(1, 14), Quant::new(2, 14)],
            zfast_min: q0.zfast,
            flat_max: -1,
            maxv: 16383,
            lev1: &STATIC_LOSSY_LEV1[0],
            lev9: &STATIC_LOSSY_LEV9[0],
        };
        let data = bits_of(&b"1".repeat(64));
        let mut br = Bits::new(&data);
        for _ in 0..63 {
            let old_sum = g[0].sum;
            let old_n = u32::from(g[0].n);
            let halve = u32::from(old_n == 64);
            let n = (old_n >> halve) + 1;
            let sum = old_sum.wrapping_add(10) >> halve;
            let k = rice_param(sum, n) as u8;
            g[0] = Stat { sum, n: n as u8, k, k1: k + 1, _pad: 0 };
        }
        assert_eq!((g[0].sum, g[0].n), (256 + 630, 64));
        br.refill();
        let _ = decode_and_update::<true>(&mut br, &mut g, 0, &tabs, 3);
        assert_eq!(g[0].n, 33);
        assert_eq!(u32::from(g[0].k), rice_param(g[0].sum, 33));
    }

    fn bits_of(bits: &[u8]) -> Vec<u8> {
        // '0'/'1' characters to bytes, zero padded.
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            if b == b'1' {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    }

    #[test]
    fn residual_code_worked_example_and_escape() {
        // 0001 | 10100101: three zeros, then eight low bits, k = 8 -> 3 << 8 | 0xA5.
        let data = bits_of(b"000110100101");
        let mut br = Bits::new(&data);
        assert_eq!(br.code(8, 41, 41, 14), 933);
        assert_eq!(933 >> 1, 466);
        // Escape: 41 zeros, a one, then 14 raw bits -> value + 1.
        let mut s = "0".repeat(41);
        s.push('1');
        s.push_str("00100100110100");
        let data = bits_of(s.as_bytes());
        let mut br = Bits::new(&data);
        assert_eq!(br.code(8, 41, 41, 14), 0b00100100110100 + 1);
        assert_eq!(br.consumed(), 56);
        // The same prefix of 40 zeros is an ordinary code (low bits follow).
        let mut s = "0".repeat(40);
        s.push('1');
        s.push_str("11111111");
        let data = bits_of(s.as_bytes());
        let mut br = Bits::new(&data);
        assert_eq!(br.code(8, 41, 41, 14), (40 << 8) | 0xFF);
    }

    #[test]
    fn long_zero_runs_terminate() {
        let data = [0u8; 10];
        let mut br = Bits::new(&data);
        let _ = br.code(3, 41, 41, 14);
        assert!(br.lost || br.consumed() > 8 * data.len() as u64);
        let mut br = Bits::new(&[]);
        let _ = br.code(0, 41, 41, 14);
        assert!(br.lost || br.consumed() > 7);
    }

    fn lcg_bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 33) as u8
            })
            .collect()
    }

    fn stream(lossless: bool, xtrans: bool, bits: u8, data_len: usize, seed: u64) -> Vec<u8> {
        let mut h = vec![0x49, 0x53, lossless as u8, if xtrans { 16 } else { 0 }, bits];
        h.extend_from_slice(&6u16.to_be_bytes());
        h.extend_from_slice(&768u16.to_be_bytes());
        h.extend_from_slice(&768u16.to_be_bytes());
        h.extend_from_slice(&0x300u16.to_be_bytes());
        h.push(1);
        h.extend_from_slice(&1u16.to_be_bytes());
        h.extend_from_slice(&(data_len as u32).to_be_bytes());
        h.extend_from_slice(&[0; 12]);
        if !lossless {
            h.push(5);
            h.extend_from_slice(&[0; 15]);
        }
        h.extend_from_slice(&lcg_bytes(seed, data_len));
        h
    }

    fn rggb() -> ColorTile {
        let mut t = [[1u8; 6]; 6];
        for (y, row) in t.iter_mut().enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                *v = [[0, 1], [1, 2]][y % 2][x % 2];
            }
        }
        t
    }

    #[test]
    fn decode_checks_sizes_and_regions() {
        let d = stream(true, false, 14, 20000, 5);
        let f = FujiCompressed::new(&d).unwrap();
        let mut out = vec![0u16; 768 * 6];
        let t = rggb();
        assert!(matches!(f.decode(&mut out, 768, 12, &t, false), Err(Error::InvalidArgument(_))));
        assert!(matches!(f.decode(&mut out, 767, 6, &t, false), Err(Error::InvalidArgument(_))));
        let bad = |r: Rect, len: usize| {
            let mut o = vec![0u16; len];
            matches!(f.decode_region(&mut o, r, &t, false), Err(Error::InvalidArgument(_)))
        };
        assert!(bad(Rect { x: 700, y: 0, width: 100, height: 1 }, 100));
        assert!(bad(Rect { x: 0, y: 5, width: 1, height: 2 }, 2));
        assert!(bad(Rect { x: 0, y: 0, width: 10, height: 10 }, 99));
        // An empty rectangle succeeds and leaves the output alone.
        let mut o = vec![9u16; 4];
        f.decode_region(&mut o, Rect { x: 3, y: 1, width: 0, height: 4 }, &t, false).unwrap();
        assert_eq!(o, vec![9; 4]);
    }

    #[test]
    fn empty_stripe_fails_and_writes_nothing() {
        let d = stream(true, true, 14, 0, 1);
        let f = FujiCompressed::new(&d).unwrap();
        let mut out = vec![0x1234u16; 768 * 6];
        let e = f.decode(&mut out, 768, 6, &XTRANS_TILE, false).unwrap_err();
        assert!(e.to_string().contains("truncated Fuji compressed block"));
        assert!(out.iter().all(|&v| v == 0x1234));
    }

    const XTRANS_TILE: ColorTile = [
        [1, 1, 0, 1, 1, 2],
        [1, 1, 2, 1, 1, 0],
        [2, 0, 1, 0, 2, 1],
        [1, 1, 2, 1, 1, 0],
        [1, 1, 0, 1, 1, 2],
        [0, 2, 1, 2, 0, 1],
    ];

    #[test]
    fn arbitrary_bytes_never_panic_and_are_deterministic() {
        for (i, &(ll, xt, bits)) in
            [(true, true, 14u8), (false, true, 12), (true, false, 16), (false, false, 14)].iter().enumerate()
        {
            for len in [0usize, 7, 300, 9000, 40000] {
                let d = stream(ll, xt, bits, len, 40 + len as u64 + i as u64);
                let f = FujiCompressed::new(&d).unwrap();
                let tile = if xt { XTRANS_TILE } else { rggb() };
                let mut a = vec![0u16; 768 * 6];
                let mut b = vec![0u16; 768 * 6];
                let ra = f.decode(&mut a, 768, 6, &tile, false).is_ok();
                let rb = f.decode(&mut b, 768, 6, &tile, true).is_ok();
                assert_eq!(ra, rb);
                assert_eq!(a, b);
                if ra {
                    let max = (1u32 << bits) - 1;
                    assert!(a.iter().all(|&v| u32::from(v) <= max));
                }
            }
        }
    }

    #[test]
    fn header_garbage_never_panics() {
        let base = lcg_bytes(99, 4096);
        for i in 0..2000usize {
            let mut d = base[i..i + 64].to_vec();
            if i % 2 == 0 {
                d[0] = 0x49;
                d[1] = 0x53;
            }
            let _ = FujiHeader::parse(&d);
            let _ = FujiCompressed::new(&d);
        }
    }
}
