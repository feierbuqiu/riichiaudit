//! Rebuilds a riichi player's hand from playing habits: which tile would a player discard from these 14, and would they
//! declare riichi?  Then, which hands would produce exactly this river?  Standard library only; see README.md.
//!
//! The commands are listed below; the program prints the list when it is started without arguments.  Discard models:
//! .txt boosted trees (LightGBM), .net a small network, .n3 / .n4 networks with more inputs.  Tile kinds 0-33: man 0-8,
//! pin 9-17, sou 18-26, east south west north white green red 27-33; red fives count as fives.  Numbers in all files
//! are little-endian.
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, fs, thread, time::Instant};

/// Command, arguments (an optional one in square brackets) and purpose.
const COMMANDS: [(&str, &str, &str); 11] = [
    (
        "sim",
        "<discard model> <riichi model> <out> <count> <threads> <seed>",
        "play at the constructed table: the learned habit plays, tiles are dealt at random until riichi.  Writes the \
         positions in the format of post, <out>.waits (one u64 per position, bit k: kind k is waited on) and \
         <out>.flat (rows of fixed length for training a reading model)",
    ),
    (
        "post",
        "<positions> <discard model> <riichi model> <out> <threads> <first batch> <kept> <seed> [first N]",
        "rebuild the hands.  Writes 38 f32 per position: the chance of each of the 34 kinds being waited on, then four \
         diagnostics (hands of the first batch that still have descendants, smallest effective share of the weighted \
         hands, logarithm of the total weight, difference between two halves of the walk of CHAINS and STEPS)",
    ),
    (
        "small",
        "<discard model> <riichi model> <count> <seed> <threads>",
        "check: small tile pools, everything enumerated and compared with the rebuilt answer",
    ),
    (
        "score",
        "<problems> <discard model> <riichi model> <out> <threads>",
        "the chance that the learned habit makes the actual discard, and riichi when it leaves tenpai",
    ),
    (
        "feat",
        "<problems> <out> <threads>",
        "one row of features per problem and discardable tile, to train boosted trees",
    ),
    (
        "ten",
        "<problems> <out> <threads>",
        "discards that leave tenpai: features of the actual discard, and whether riichi was declared",
    ),
    (
        "same",
        "<problems> <count>",
        "check: shanten and acceptance of all discards together equal those computed hand by hand",
    ),
    (
        "each",
        "<problems> <discard model> <riichi model> <count>",
        "check: candidates scored together equal those scored one at a time",
    ),
    (
        "raw",
        "<rows of feat> <boosted trees> <out> <count>",
        "check: one f64 score per row, to compare with LightGBM's own",
    ),
    (
        "probe",
        "<problems> <discard model> <riichi model> <out> <count>",
        "check: scores of the candidates of the first problems, to compare with another implementation",
    ),
    (
        "bench",
        "<problems> <discard model> <riichi model> <count>",
        "how long each step takes",
    ),
];
const ENVIRONMENT: &str = "\
Environment:
  KARAGIRI  three numbers: the chance that a tile is recorded as a hand discard when the same kind was drawn (usual
            tiles, fives, riichi tile)
  SHARP     factor on the score gaps between candidates (how fixed the play is)
  EVEN      power of the weights at resampling
  TURNS     share of riichi at each discard in sim (comma separated)
  FLAT      sim writes only <out>.flat and <out>.waits
  CHAINS, STEPS   after rebuilding, walk on from this many hands for this many steps (change the waiting block, a
            group, the order).  The walk cannot cross between seven pairs, a single wait and other readings, whose
            shares come from the rebuilding, so use many hands and chains
  FIRST, KEEP     hands drawn and kept in small
  DIAG      post reports the effective share of the hands after every discard";

/// Prints how to use one command, or all of them, and ends the program.
fn usage(command: Option<&(&str, &str, &str)>) -> ! {
    let chosen = command.map_or(&COMMANDS[..], std::slice::from_ref);
    for (name, arguments, purpose) in chosen {
        eprintln!("habit {name} {arguments}\n    {purpose}");
    }
    if command.is_none() {
        eprintln!("{ENVIRONMENT}");
    }
    std::process::exit(2)
}

type Row = [u8; 10]; // tiles still missing for j groups (0 to 4) without or with a pair: [j + 5 * pair]
type Hand = [u8; 34];
const INF: u8 = 40;
static ASKED: AtomicUsize = AtomicUsize::new(0); // how often the habit was asked
const F: usize = 57; // number of features
const CTX: usize = 16;

struct Tab {
    s: Vec<Row>,
    z: Vec<Row>,
    bs: Vec<[u8; 5]>,
    bz: Vec<[u8; 5]>,
    // bs, bz: for the best split of one suit, how many groups, two-sided shapes, closed or edge shapes, pairs,
    // single tiles
}

/// The best split of one suit: groups first, then two-sided shapes, pairs, closed and edge shapes.  Looks at this
/// suit only; used for the features.
fn blocks(n: usize, runs: bool) -> Vec<[u8; 5]> {
    let size = 5usize.pow(n as u32);
    let pw: Vec<usize> = (0..n).map(|i| 5usize.pow(i as u32)).collect();
    let mut o = vec![[0u8; 5]; size + 1];
    let mut v = vec![0f32; size];
    for c in 1..size {
        let d = |i: usize| c / pw[i] % 5;
        let i = (0..n).find(|&i| d(i) > 0).unwrap();
        let mut best = (f32::MIN, 0usize, 0usize);
        let mut go = |rest: usize, w: f32, k: usize| {
            let x = v[rest] + w;
            if x > best.0 {
                best = (x, rest, k);
            }
        };
        go(c - pw[i], 0.0, 4);
        if d(i) >= 2 {
            go(c - 2 * pw[i], 3.6, 3);
        }
        if d(i) >= 3 {
            go(c - 3 * pw[i], 10.0, 0);
        }
        if runs {
            if i + 1 < n && d(i + 1) > 0 {
                go(
                    c - pw[i] - pw[i + 1],
                    if i == 0 || i + 1 == n - 1 { 3.3 } else { 4.2 },
                    if i == 0 || i + 1 == n - 1 { 2 } else { 1 },
                );
            }
            if i + 2 < n && d(i + 2) > 0 {
                go(c - pw[i] - pw[i + 2], 3.4, 2);
                if d(i + 1) > 0 {
                    go(c - pw[i] - pw[i + 1] - pw[i + 2], 10.0, 0);
                }
            }
        }
        v[c] = best.0;
        o[c] = o[best.1];
        o[c][best.2] += 1;
    }
    o
}

fn table(n: usize, runs: bool) -> Vec<Row> {
    let size = 5usize.pow(n as u32);
    let pw: Vec<usize> = (0..n).map(|i| 5usize.pow(i as u32)).collect();
    let mut sets: Vec<[usize; 3]> = (0..n).map(|i| [i, i, i]).collect();
    if runs {
        for i in 0..n - 2 {
            sets.push([i, i + 1, i + 2]);
        }
    }
    let mut mask = vec![0u16; size];
    fn rec(from: usize, j: usize, cnt: &mut Vec<u8>, c: usize, sets: &[[usize; 3]], pw: &[usize], mask: &mut Vec<u16>) {
        mask[c] |= 1 << j;
        for i in 0..cnt.len() {
            if cnt[i] + 2 <= 4 {
                mask[c + 2 * pw[i]] |= 1 << (j + 5);
            }
        }
        if j == 4 {
            return;
        }
        for s in from..sets.len() {
            let t = sets[s];
            for &x in &t {
                cnt[x] += 1;
            }
            if t.iter().all(|&x| cnt[x] <= 4) {
                rec(
                    s,
                    j + 1,
                    cnt,
                    c + t.iter().map(|&x| pw[x]).sum::<usize>(),
                    sets,
                    pw,
                    mask,
                );
            }
            for &x in &t {
                cnt[x] -= 1;
            }
        }
    }
    rec(0, 0, &mut vec![0; n], 0, &sets, &pw, &mut mask);
    for c in 0..size {
        let mut m = mask[c];
        for i in 0..n {
            if c / pw[i] % 5 > 0 {
                m |= mask[c - pw[i]];
            }
        }
        mask[c] = m;
    }
    let mut d = vec![[0u8; 10]; size + 1];
    for c in (0..size).rev() {
        for b in 0..10 {
            if mask[c] >> b & 1 == 0 {
                let mut v = INF;
                for i in 0..n {
                    if c / pw[i] % 5 < 4 {
                        v = v.min(d[c + pw[i]][b] + 1);
                    }
                }
                d[c][b] = v.min(INF);
            }
        }
    }
    d
}

const PW: [usize; 34] = {
    let mut p = [0usize; 34];
    let five = [1usize, 5, 25, 125, 625, 3125, 15625, 78125, 390625];
    let mut k = 0;
    while k < 34 {
        p[k] = five[k % 9];
        k += 1;
    }
    p
};
#[inline]
fn suit(k: usize) -> usize {
    k / 9
}
#[inline]
fn index(h: &Hand) -> [usize; 4] {
    let mut v = [0; 4];
    for k in 0..34 {
        v[suit(k)] += h[k] as usize * PW[k];
    }
    v
}
// The few vector operations exist twice: x86 code when the compiler may use AVX2 and FMA (for example with
// RUSTFLAGS="-C target-cpu=native"), and plain Rust otherwise or with `--features portable`.  Both give the same bytes.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    not(feature = "portable")
))]
mod ops {
    use super::Row;
    use std::arch::x86_64::*;

    pub type Reg = __m128i;

    /// One row of 10 numbers in a 16-byte register (the other 6 belong to the next row and are not used).  The tables
    /// keep one extra row, so nothing is read out of bounds.
    #[inline(always)]
    pub fn ld(a: &Row) -> Reg {
        unsafe { _mm_loadu_si128(a.as_ptr() as *const __m128i) }
    }

    /// Shuffle masks: slot j takes b[j - x] (0x80 when there is none).  low: the first five slots take from the first
    /// five, the last five from the last five; otherwise only the last five slots are filled, from the first five.
    const fn slide(x: usize, low: bool) -> [u8; 16] {
        let mut m = [0x80u8; 16];
        let mut j = 0;
        while j < 5 {
            if j >= x {
                if low {
                    m[j] = (j - x) as u8;
                    m[j + 5] = (5 + j - x) as u8;
                } else {
                    m[j + 5] = (j - x) as u8;
                }
            }
            j += 1;
        }
        m
    }
    const SL: [[u8; 16]; 5] = [
        slide(0, true),
        slide(1, true),
        slide(2, true),
        slide(3, true),
        slide(4, true),
    ];
    const SR: [[u8; 16]; 5] = [
        slide(0, false),
        slide(1, false),
        slide(2, false),
        slide(3, false),
        slide(4, false),
    ];

    /// o[j + 5p] = the smallest number of missing tiles over all ways of splitting j groups (and the pair) between a
    /// and b.
    #[inline(always)]
    pub fn mix(a: Reg, b: Reg) -> Reg {
        unsafe {
            let mut o = _mm_set1_epi8(-1);
            let hi = _mm_set1_epi8(-128i8);
            macro_rules! go {
                ($x:expr) => {
                    let l = _mm_loadu_si128(SL[$x].as_ptr() as *const __m128i);
                    let r = _mm_loadu_si128(SR[$x].as_ptr() as *const __m128i);
                    // slots without a value are shuffled to 0 and then set to 255 with the mask (the sign bit of 0x80)
                    let u = _mm_or_si128(_mm_shuffle_epi8(b, l), _mm_cmpeq_epi8(l, hi));
                    let v = _mm_or_si128(_mm_shuffle_epi8(b, r), _mm_cmpeq_epi8(r, hi));
                    o = _mm_min_epu8(
                        o,
                        _mm_adds_epu8(u, _mm_shuffle_epi8(a, _mm_set1_epi8($x as i8))),
                    );
                    o = _mm_min_epu8(
                        o,
                        _mm_adds_epu8(v, _mm_shuffle_epi8(a, _mm_set1_epi8($x as i8 + 5))),
                    );
                };
            }
            go!(0);
            go!(1);
            go!(2);
            go!(3);
            go!(4);
            o
        }
    }

    /// The group capacities of b reversed, so that fin can add position by position.
    #[inline(always)]
    pub fn flip(b: Reg) -> Reg {
        unsafe {
            _mm_or_si128(
                _mm_shuffle_epi8(b, _mm_setr_epi8(9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, -1, -1)),
                _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1),
            )
        }
    }

    /// Tiles missing for four groups and a pair, minus one.  b must have been through flip.
    #[inline(always)]
    pub fn fin(a: Reg, b: Reg) -> i32 {
        unsafe {
            let v = _mm_adds_epu8(a, b);
            let w = _mm_min_epu8(v, _mm_srli_epi16(v, 8));
            (_mm_extract_epi16(_mm_minpos_epu16(w), 0) & 255) - 1
        }
    }

    pub fn store(x: Reg) -> Row {
        let mut o = [0u8; 16];
        unsafe { _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, x) };
        let mut r = [0u8; 10];
        r.copy_from_slice(&o[..10]);
        r
    }

    /// s += sum over i in r of a[i] * w[i], with the 64 numbers kept in 8 registers.
    #[inline(always)]
    pub fn add64(s: &mut [f32; 64], w: &[[f32; 64]], a: &[f32], r: std::ops::Range<usize>) {
        assert!(r.end <= w.len() && r.end <= a.len());
        unsafe {
            let p = s.as_mut_ptr();
            let (mut s0, mut s1, mut s2, mut s3) = (
                _mm256_loadu_ps(p),
                _mm256_loadu_ps(p.add(8)),
                _mm256_loadu_ps(p.add(16)),
                _mm256_loadu_ps(p.add(24)),
            );
            let (mut s4, mut s5, mut s6, mut s7) = (
                _mm256_loadu_ps(p.add(32)),
                _mm256_loadu_ps(p.add(40)),
                _mm256_loadu_ps(p.add(48)),
                _mm256_loadu_ps(p.add(56)),
            );
            for i in r {
                let v = _mm256_broadcast_ss(a.get_unchecked(i));
                let q = w.get_unchecked(i).as_ptr();
                s0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q), s0);
                s1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(8)), s1);
                s2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(16)), s2);
                s3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(24)), s3);
                s4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(32)), s4);
                s5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(40)), s5);
                s6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(48)), s6);
                s7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(q.add(56)), s7);
            }
            _mm256_storeu_ps(p, s0);
            _mm256_storeu_ps(p.add(8), s1);
            _mm256_storeu_ps(p.add(16), s2);
            _mm256_storeu_ps(p.add(24), s3);
            _mm256_storeu_ps(p.add(32), s4);
            _mm256_storeu_ps(p.add(40), s5);
            _mm256_storeu_ps(p.add(48), s6);
            _mm256_storeu_ps(p.add(56), s7);
        }
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    not(feature = "portable")
)))]
mod ops {
    use super::Row;

    pub type Reg = Row;

    #[inline(always)]
    pub fn ld(a: &Row) -> Reg {
        *a
    }

    /// o[j + 5p] = the smallest number of missing tiles over all ways of splitting j groups (and the pair) between a
    /// and b.
    #[inline(always)]
    pub fn mix(a: Reg, b: Reg) -> Reg {
        let mut o = [255u8; 10];
        for x in 0..5 {
            for j in x..5 {
                o[j] = o[j].min(b[j - x].saturating_add(a[x]));
                let with_pair = b[5 + j - x].saturating_add(a[x]).min(b[j - x].saturating_add(a[x + 5]));
                o[j + 5] = o[j + 5].min(with_pair);
            }
        }
        o
    }

    /// The group capacities of b reversed, so that fin can add position by position.
    #[inline(always)]
    pub fn flip(b: Reg) -> Reg {
        let mut o = [0u8; 10];
        for i in 0..10 {
            o[i] = b[9 - i];
        }
        o
    }

    /// Tiles missing for four groups and a pair, minus one.  b must have been through flip.
    #[inline(always)]
    pub fn fin(a: Reg, b: Reg) -> i32 {
        let mut m = 255u8;
        for i in 0..10 {
            m = m.min(a[i].saturating_add(b[i]));
        }
        m as i32 - 1
    }

    pub fn store(x: Reg) -> Row {
        x
    }

    /// s += sum over i in r of a[i] * w[i], fused like the vector instructions, so the results are identical.
    #[inline(always)]
    pub fn add64(s: &mut [f32; 64], w: &[[f32; 64]], a: &[f32], r: std::ops::Range<usize>) {
        assert!(r.end <= w.len() && r.end <= a.len());
        for i in r {
            let v = a[i];
            for (y, &weight) in s.iter_mut().zip(w[i].iter()) {
                *y = v.mul_add(weight, *y);
            }
        }
    }
}

use ops::{add64, fin, flip, ld, mix, store};

#[inline]
fn merge(a: &Row, b: &Row) -> Row {
    store(mix(ld(a), ld(b)))
}

/// For 13 tiles: shanten, accepted tiles (bit mask), shanten of the standard form, shanten of seven pairs.
fn look(t: &Tab, h: &Hand, ix: &[usize; 4]) -> (i32, u64, i32, i32) {
    let r = [ld(&t.s[ix[0]]), ld(&t.s[ix[1]]), ld(&t.s[ix[2]]), ld(&t.z[ix[3]])];
    let (m01, m23) = (mix(r[0], r[1]), mix(r[2], r[3]));
    let o = [
        flip(mix(r[1], m23)),
        flip(mix(r[0], m23)),
        flip(mix(r[3], m01)),
        flip(mix(r[2], m01)),
    ];
    let std = fin(r[0], o[0]);
    let (mut kinds, mut pairs) = (0i32, 0i32);
    for k in 0..34 {
        kinds += (h[k] > 0) as i32;
        pairs += (h[k] > 1) as i32;
    }
    let ct = 6 - pairs + (7 - kinds).max(0);
    let sh = std.min(ct);
    let mut m = 0u64;
    for a in 0..34 {
        if h[a] >= 4 {
            continue;
        }
        let s = suit(a);
        let row = if s < 3 {
            &t.s[ix[s] + PW[a]]
        } else {
            &t.z[ix[3] + PW[a]]
        };
        let mut d = fin(ld(row), o[s]);
        if ct == sh {
            d = d.min(6 - pairs - (h[a] == 1) as i32 + (7 - kinds - (h[a] == 0) as i32).max(0));
        }
        if d < sh {
            m |= 1 << a;
        }
    }
    (sh, m, std, ct)
}

/// What look gives after discarding each kind of 14 tiles; the steps that combine the four suits are shared.
fn look_all(t: &Tab, g: &Hand, ix: &[usize; 4], out: &mut Vec<(usize, i32, u64, i32, i32)>) {
    out.clear();
    let row = |s: usize, i: usize| -> &Row {
        if s < 3 {
            &t.s[i]
        } else {
            &t.z[i]
        }
    };
    let r = [
        ld(row(0, ix[0])),
        ld(row(1, ix[1])),
        ld(row(2, ix[2])),
        ld(row(3, ix[3])),
    ];
    let mut two = [[r[0]; 4]; 4];
    for a in 0..4 {
        for b in a + 1..4 {
            two[a][b] = mix(r[a], r[b]);
            two[b][a] = two[a][b];
        }
    }
    let (mut kinds, mut pairs) = (0i32, 0i32);
    for k in 0..34 {
        kinds += (g[k] > 0) as i32;
        pairs += (g[k] > 1) as i32;
    }
    for s in 0..4 {
        let (lo, hi) = (9 * s, (9 * s + 9).min(34));
        if (lo..hi).all(|k| g[k] == 0) {
            continue;
        }
        let oth = [(s + 1) % 4, (s + 2) % 4, (s + 3) % 4];
        let mine = flip(mix(r[oth[0]], two[oth[1]][oth[2]]));
        for k in lo..hi {
            if g[k] == 0 {
                continue;
            }
            let base = ix[s] - PW[k];
            let now = ld(row(s, base));
            let std = fin(now, mine);
            let (kn, pn) = (kinds - (g[k] == 1) as i32, pairs - (g[k] == 2) as i32);
            let ct = 6 - pn + (7 - kn).max(0);
            let sh = std.min(ct);
            let mut m = 0u64;
            let plus = |a: usize, h: u8| -> i32 {
                6 - pn - (h == 1) as i32 + (7 - kn - (h == 0) as i32).max(0) + if a > 33 { 99 } else { 0 }
            };
            for a in lo..hi {
                let h = g[a] - (a == k) as u8;
                if h >= 4 {
                    continue;
                }
                let mut d = fin(ld(row(s, base + PW[a])), mine);
                if ct == sh {
                    d = d.min(plus(a, h));
                }
                if d < sh {
                    m |= 1 << a;
                }
            }
            for j in 0..3 {
                let o = oth[j];
                let (x, y) = (oth[(j + 1) % 3], oth[(j + 2) % 3]);
                let all = flip(mix(now, two[x][y]));
                for a in 9 * o..(9 * o + 9).min(34) {
                    if g[a] >= 4 {
                        continue;
                    }
                    let mut d = fin(ld(row(o, ix[o] + PW[a])), all);
                    if ct == sh {
                        d = d.min(plus(a, g[a]));
                    }
                    if d < sh {
                        m |= 1 << a;
                    }
                }
            }
            out.push((k, sh, m, std, ct));
        }
    }
}

#[derive(Clone)]
struct State {
    vis: Hand,
    dor: Hand,
    own: Hand,
    ctx: [i16; CTX],
} // own: the player's own discards before this one

/// One feature row for every discardable kind of 14 tiles (g).  Returns the candidates and the shanten after each.
fn feats(t: &Tab, g: &Hand, st: &State, out: &mut Vec<f32>, cand: &mut Vec<u8>, sh: &mut Vec<i32>) {
    out.clear();
    cand.clear();
    sh.clear();
    let ix = index(g);
    let (c, vis, dor) = (&st.ctx, &st.vis, &st.dor);
    let mut un = [0i32; 34];
    for k in 0..34 {
        un[k] = (4 - vis[k] as i32 - g[k] as i32).max(0);
    }
    // tile, shanten, copies accepted, kinds accepted, standard shanten, seven-pairs shanten, furiten after the
    // discard, best split after it
    let mut got: Vec<(usize, i32, i32, i32, i32, i32, bool, [i32; 5])> = Vec::with_capacity(14);
    let mut river = 0u64;
    for k in 0..34 {
        if st.own[k] > 0 {
            river |= 1 << k;
        }
    }
    let parts = [t.bs[ix[0]], t.bs[ix[1]], t.bs[ix[2]], t.bz[ix[3]]];
    let sum = |s: usize, x: [u8; 5]| -> [i32; 5] {
        let mut o = [0i32; 5];
        for j in 0..4 {
            let y = if j == s { x } else { parts[j] };
            for z in 0..5 {
                o[z] += y[z] as i32;
            }
        }
        o
    };
    let mut every = Vec::with_capacity(14);
    look_all(t, g, &ix, &mut every);
    for &(k, s, m, std, ct) in &every {
        let mut u = 0;
        let mut z = m;
        while z != 0 {
            u += un[z.trailing_zeros() as usize];
            z &= z - 1;
        }
        let q = suit(k);
        let y = if q < 3 {
            t.bs[ix[q] - PW[k]]
        } else {
            t.bz[ix[3] - PW[k]]
        };
        got.push((
            k,
            s,
            u,
            m.count_ones() as i32,
            std,
            ct,
            s == 0 && (river | 1 << k) & m != 0,
            sum(q, y),
        ));
    }
    let low = got.iter().map(|x| x.1).min().unwrap();
    let best = got.iter().filter(|x| x.1 == low).map(|x| x.2).max().unwrap();
    let (mut nd, mut hon, mut ter, mut pr, mut tr) = (0i32, 0i32, 0i32, 0i32, 0i32);
    let mut su = [0i32; 4];
    for k in 0..34 {
        let n = g[k] as i32;
        nd += n * dor[k] as i32;
        su[suit(k)] += n;
        pr += (n == 2) as i32;
        tr += (n >= 3) as i32;
        if k >= 27 {
            hon += n;
        } else if k % 9 == 0 || k % 9 == 8 {
            ter += n;
        }
    }
    let mut so = [su[0], su[1], su[2]];
    so.sort();
    let (rw, sw) = (27 + c[3] as usize, 27 + c[4] as usize);
    let topr = got.iter().filter(|x| x.1 == low).map(|x| x.7[1]).max().unwrap();
    let yk = (27..34)
        .filter(|&k| g[k] >= 2 && (k >= 31 || k == rw || k == sw))
        .count() as f32;
    let mut os = [0i32; 4];
    for k in 0..34 {
        os[suit(k)] += st.own[k] as i32;
    }
    for &(k, s, u, n, std, ct, fur, bl) in &got {
        let num = k < 27;
        let m = k % 9;
        let at = |d: i32| -> f32 {
            let x = m as i32 + d;
            if num && x >= 0 && x <= 8 {
                g[(k as i32 + d) as usize] as f32
            } else {
                -1.0
            }
        };
        let mut far = 99i32;
        if num {
            for d in 0..27 {
                if dor[d] > 0 && suit(d) == suit(k) {
                    far = far.min((d as i32 - k as i32).abs());
                }
            }
        } else if dor[k] > 0 {
            far = 0;
        }
        let val = if k >= 31 {
            1
        } else if k >= 27 {
            (k == rw) as i32 + (k == sw) as i32
        } else {
            0
        };
        let yao = !num || m == 0 || m == 8;
        for i in 0..13 {
            out.push(c[i] as f32);
        }
        out.extend_from_slice(&[
            low as f32,
            best as f32,
            nd as f32,
            hon as f32,
            ter as f32,
            pr as f32,
            tr as f32,
            so[2] as f32,
            so[1] as f32,
            yk,
            topr as f32,
        ]);
        out.extend_from_slice(&[
            k as f32,
            if num { m.min(8 - m) as f32 } else { 5.0 },
            (s - low) as f32,
            u as f32,
            n as f32,
            u as f32 / best.max(1) as f32,
            dor[k] as f32,
            far as f32,
            g[k] as f32,
            vis[k] as f32,
            val as f32,
            at(-2),
            at(-1),
            at(1),
            at(2),
            if num { su[suit(k)] as f32 } else { -1.0 },
            ct as f32,
            std as f32,
            (hon + ter - yao as i32) as f32,
            (nd - dor[k] as i32) as f32,
            (num && at(-1) <= 0.0 && at(1) <= 0.0 && at(-2) <= 0.0 && at(2) <= 0.0) as i32 as f32,
            (best - u) as f32,
            un[k] as f32,
            bl[0] as f32,
            bl[1] as f32,
            bl[2] as f32,
            bl[3] as f32,
            bl[4] as f32,
            (topr - bl[1]) as f32,
            st.own[k] as f32,
            os[suit(k)] as f32,
            fur as i32 as f32,
            (bl[1] * 2 + bl[2] + bl[3]) as f32,
        ]);
        cand.push(k as u8);
        sh.push(s);
    }
    debug_assert!(out.len() == F * cand.len());
}

#[derive(Clone, Copy)]
struct Node {
    t: f32,
    f: u16,
    l: i16,
    r: i16,
}
struct Gb {
    n: Vec<Node>,
    v: Vec<f64>,
    at: Vec<(usize, usize)>,
} // at: where each tree's nodes and leaves start; a tree without splits has node start usize::MAX
impl Gb {
    fn read(p: &str) -> Gb {
        let s = fs::read_to_string(p).expect(p);
        let mut o = Gb {
            n: vec![],
            v: vec![],
            at: vec![],
        };
        for b in s.split("\nTree=").skip(1) {
            let get = |k: &str| -> Vec<f64> {
                b.lines()
                    .find(|l| l.starts_with(k) && l.as_bytes()[k.len()] == b'=')
                    .map_or(vec![], |l| {
                        l[k.len() + 1..]
                            .split_whitespace()
                            .map(|x| x.parse().unwrap())
                            .collect()
                    })
            };
            assert!(get("num_cat")[0] == 0.0);
            let (f, th, l, r) = (
                get("split_feature"),
                get("threshold"),
                get("left_child"),
                get("right_child"),
            );
            o.at.push((if f.is_empty() { usize::MAX } else { o.n.len() }, o.v.len()));
            for i in 0..f.len() {
                o.n.push(Node {
                    t: th[i] as f32,
                    f: f[i] as u16,
                    l: l[i] as i16,
                    r: r[i] as i16,
                });
            }
            o.v.extend(get("leaf_value"));
        }
        o
    }
    /// The score of one row (any number of columns).
    fn one(&self, row: &[f32]) -> f64 {
        let mut o = 0.0;
        for &(a, v) in &self.at {
            if a == usize::MAX {
                o += self.v[v];
                continue;
            }
            let nodes = &self.n[a..];
            let mut n = 0i16;
            while n >= 0 {
                let q = nodes[n as usize];
                n = if row[q.f as usize] <= q.t { q.l } else { q.r };
            }
            o += self.v[v + !n as usize];
        }
        o
    }
    /// The scores of several rows (F columns each), tree by tree so that memory is not reloaded.
    #[inline]
    fn raw(&self, x: &[f32], o: &mut Vec<f64>) {
        let m = x.len() / F;
        o.clear();
        o.resize(m, 0.0);
        for &(a, v) in &self.at {
            if a == usize::MAX {
                for y in o.iter_mut() {
                    *y += self.v[v];
                }
                continue;
            }
            let nodes = &self.n[a..];
            for j in 0..m {
                let row = &x[j * F..j * F + F];
                let mut n = 0i16;
                while n >= 0 {
                    let q = nodes[n as usize];
                    n = if row[q.f as usize] <= q.t { q.l } else { q.r };
                }
                o[j] += self.v[v + !n as usize];
            }
        }
    }
}
/// Small network (.net).  The binned columns are those of BINS.
const BINS: [(usize, &[f32]); 7] = [
    (26, &[0.0, 1.0]),
    (13, &[0.0, 1.0, 2.0, 3.0]),
    (25, &[0.0, 1.0, 2.0, 3.0, 4.0]),
    (34, &[0.0, 1.0]),
    (32, &[1.0, 2.0, 3.0]),
    (36, &[0.0, 1.0]),
    (37, &[0.0, 1.0]),
];
struct Layer {
    ni: usize,
    no: usize,
    w: Vec<[f32; 64]>,
    b: Vec<f32>,
    one: Vec<f32>,
} // weights in blocks of 64: [block][input], padded with zeros
struct Mlp {
    mean: Vec<f32>,
    inv: Vec<f32>,
    l: Vec<Layer>,
}
// the first 24 columns are the same for all candidates of one problem (with the smallest-shanten bins), so they are
// multiplied once
const SAME: usize = 24;
impl Mlp {
    fn read(p: &str) -> Mlp {
        let b = fs::read(p).expect(p);
        let i = |k: usize| i32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]) as usize;
        let n = i(0);
        assert!(i(1) == F);
        let dim: Vec<usize> = (0..=n).map(|k| i(2 + k)).collect();
        let mut at = 4 * (3 + n);
        let mut take = |m: usize| -> Vec<f32> {
            let v = b[at..at + 4 * m]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            at += 4 * m;
            v
        };
        let mean = take(F);
        let inv: Vec<f32> = take(F).iter().map(|x| 1.0 / x).collect();
        assert!(dim[0] == F + BINS.iter().map(|x| x.1.len()).sum::<usize>());
        let l = (0..n)
            .map(|k| {
                let (a, o) = (dim[k], dim[k + 1]);
                let v = take(a * o);
                let m = o.div_ceil(64);
                let mut w = vec![[0f32; 64]; m * a];
                for y in 0..o {
                    for x in 0..a {
                        w[y / 64 * a + x][y % 64] = v[y * a + x];
                    }
                }
                let mut b = take(o);
                b.resize(m * 64, 0.0);
                Layer {
                    ni: a,
                    no: o,
                    w,
                    b,
                    one: if o == 1 { v } else { vec![] },
                }
            })
            .collect();
        Mlp { mean, inv, l }
    }
    fn raw(&self, x: &[f32], out: &mut Vec<f64>) {
        out.clear();
        let mut a = [0f32; 256];
        let mut o = [0f32; 256];
        let l0 = &self.l[0];
        let m0 = l0.b.len() / 64;
        let mut base = [[0f32; 64]; 4];
        for (n, row) in x.chunks_exact(F).enumerate() {
            for i in if n == 0 { 0 } else { SAME }..F {
                a[i] = ((row[i] - self.mean[i]) * self.inv[i]).clamp(-5.0, 5.0);
            }
            let mut j = F;
            for (c, vs) in &BINS {
                for v in *vs {
                    a[j] = (row[*c] == *v) as i32 as f32;
                    j += 1;
                }
            } // bin order: 2 for extra shanten, 4 for smallest shanten, then the others
            if n == 0 {
                for c in 0..m0 {
                    let mut s = [0f32; 64];
                    s.copy_from_slice(&l0.b[c * 64..c * 64 + 64]);
                    let w = &l0.w[c * l0.ni..];
                    add64(&mut s, w, &a, 0..SAME);
                    add64(&mut s, w, &a, F + 2..F + 6);
                    base[c] = s;
                }
            }
            for c in 0..m0 {
                let mut s = base[c];
                let w = &l0.w[c * l0.ni..];
                add64(&mut s, w, &a, SAME..F + 2);
                add64(&mut s, w, &a, F + 6..l0.ni);
                o[c * 64..c * 64 + 64].copy_from_slice(&s);
            }
            for l in &self.l[1..] {
                for y in 0..l.ni {
                    a[y] = o[y].max(0.0);
                }
                if l.no == 1 {
                    let mut s = [0f32; 8];
                    for (x, y) in a[..l.ni].chunks_exact(8).zip(l.one.chunks_exact(8)) {
                        for z in 0..8 {
                            s[z] += x[z] * y[z];
                        }
                    }
                    let m = l.ni / 8 * 8;
                    let mut r = l.b[0] + s.iter().sum::<f32>();
                    for i in m..l.ni {
                        r += a[i] * l.one[i];
                    }
                    o[0] = r;
                    continue;
                }
                for c in 0..l.b.len() / 64 {
                    let mut s = [0f32; 64];
                    s.copy_from_slice(&l.b[c * 64..c * 64 + 64]);
                    add64(&mut s, &l.w[c * l.ni..], &a, 0..l.ni);
                    o[c * 64..c * 64 + 64].copy_from_slice(&s);
                }
            }
            out.push(o[0] as f64);
        }
    }
}
/// Third small network (.n3): the 57 numbers plus 34 slots each for hand, own discards and visible tiles (once per
/// problem), the candidate kind (one row looked up) and the tiles three and four away in the hand.
struct Net3 {
    mean: Vec<f32>,
    inv: Vec<f32>,
    ni: usize,
    h1: usize,
    h2: usize,
    w1: Vec<[f32; 64]>,
    b1: Vec<[f32; 64]>,
    kind: Vec<[f32; 64]>,
    st: Vec<[f32; 64]>,
    w2: Vec<[f32; 64]>,
    b2: Vec<[f32; 64]>,
    wm: Vec<[f32; 64]>,
    bm: Vec<[f32; 64]>,
    w3: Vec<f32>,
    b3: f32,
    w4: Vec<f32>,
    b4: f32,
    // blocks first: [block][input]; wm, bm: an extra layer, empty without one; w4, b4: the second output of the
    // fourth version (.n4), added when the candidate was just drawn, empty without it
}
impl Net3 {
    fn read(p: &str) -> Net3 {
        let b = fs::read(p).expect(p);
        let i = |k: usize| i32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]) as usize;
        let two = i(0) == 4;
        assert!((i(0) == 3 || two) && i(1) == F);
        let (ni, h1, h2) = (i(2), i(3), i(4));
        assert!(
            ni == F + BINS.iter().map(|x| x.1.len()).sum::<usize>() + 4
                && h1 % 64 == 0
                && h2 % 64 == 0
                && h1 <= 512
                && h2 <= 256
        );
        let full = b.len();
        let size = |h3: usize, head: usize| {
            4 * (head
                + 2 * F
                + ni * h1
                + h1
                + 34 * h1
                + 102 * h1
                + h1 * h2
                + h2
                + if h3 > 0 {
                    h2 * h3 + h3 + (h3 + 1) * (1 + two as usize)
                } else {
                    (h2 + 1) * (1 + two as usize)
                })
        }; // older files have one number less in the header and no third layer
        let (h3, mut at) = if full == size(0, 5) {
            (0, 20)
        } else {
            assert!(full == size(i(5), 6));
            (i(5), 24)
        };
        assert!(h3 == 0 || h3 == 64);
        let mut take = |m: usize| -> Vec<f32> {
            let v = b[at..at + 4 * m]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            at += 4 * m;
            v
        };
        let mean = take(F);
        // weights are stored as [out][in] and rearranged to [block][in][64]
        let inv = take(F).iter().map(|x| 1.0 / x).collect();
        let turn = |v: Vec<f32>, a: usize, o: usize| -> Vec<[f32; 64]> {
            let mut w = vec![[0f32; 64]; o / 64 * a];
            for y in 0..o {
                for x in 0..a {
                    w[y / 64 * a + x][y % 64] = v[y * a + x];
                }
            }
            w
        };
        let w1 = turn(take(ni * h1), ni, h1);
        let b1 = turn(take(h1), 1, h1);
        let e = take(34 * h1);
        let mut kind = vec![[0f32; 64]; h1 / 64 * 34];
        for k in 0..34 {
            for y in 0..h1 {
                kind[y / 64 * 34 + k][y % 64] = e[k * h1 + y];
            }
        }
        let st = turn(take(102 * h1), 102, h1);
        let w2 = turn(take(h1 * h2), h1, h2);
        let b2 = turn(take(h2), 1, h2);
        let (wm, bm) = if h3 > 0 {
            (turn(take(h2 * h3), h2, h3), turn(take(h3), 1, h3))
        } else {
            (vec![], vec![])
        };
        let n3 = if h3 > 0 { h3 } else { h2 };
        let w3 = take(n3);
        let w4 = if two { take(n3) } else { vec![] };
        let b3 = take(1)[0];
        let b4 = if two { take(1)[0] } else { 0.0 };
        assert!(w3.len() == 64);
        assert!(at == b.len());
        Net3 {
            mean,
            inv,
            ni,
            h1,
            h2,
            w1,
            b1,
            kind,
            st,
            w2,
            b2,
            wm,
            bm,
            w3,
            b3,
            w4,
            b4,
        }
    }
    /// All candidates of a problem together: each weight block is used for all of them before the next one, to
    /// avoid reloading memory.
    fn raw(&self, x: &[f32], g: &Hand, s: &State, out: &mut Vec<f64>, more: &mut Vec<f64>) {
        out.clear();
        more.clear();
        let m = self.h1 / 64;
        let m2 = self.h2 / 64;
        let cn = x.len() / F;
        assert!(cn <= 14);
        let mut a = [[0f32; 128]; 14];
        let mut q = [0f32; 102];
        for k in 0..34 {
            q[k] = g[k] as f32 / 2.0;
            q[34 + k] = s.own[k] as f32 / 2.0;
            q[68 + k] = s.vis[k] as f32 / 2.0;
        }
        let mut kind = [0usize; 14];
        let mut o = [[0f32; 512]; 14];
        let mut y = [[0f32; 256]; 14];
        for (n, row) in x.chunks_exact(F).enumerate() {
            let a = &mut a[n];
            for i in if n == 0 { 0 } else { SAME }..F {
                a[i] = ((row[i] - self.mean[i]) * self.inv[i]).clamp(-5.0, 5.0);
            }
            let mut j = F;
            for (c, vs) in &BINS {
                for v in *vs {
                    a[j] = (row[*c] == *v) as i32 as f32;
                    j += 1;
                }
            }
            let k = row[SAME] as usize;
            kind[n] = k;
            let r = k % 9;
            for d in [-4i32, -3, 3, 4] {
                let y = r as i32 + d;
                a[j] = if k < 27 && (0..9).contains(&y) {
                    g[(k as i32 + d) as usize] as f32
                } else {
                    -1.0
                };
                j += 1;
            }
            debug_assert!(j == self.ni);
        }
        for c in 0..m {
            // first layer: the first 24 columns, smallest shanten, hand, discards and table once per problem
            let w = &self.w1[c * self.ni..];
            let mut base = self.b1[c];
            add64(&mut base, w, &a[0], 0..SAME);
            add64(&mut base, w, &a[0], F + 2..F + 6);
            add64(&mut base, &self.st[c * 102..], &q, 0..102);
            for n in 0..cn {
                let mut z = base;
                add64(&mut z, w, &a[n], SAME..F + 2);
                add64(&mut z, w, &a[n], F + 6..self.ni);
                let e = &self.kind[c * 34 + kind[n]];
                let o = &mut o[n][c * 64..c * 64 + 64];
                for y in 0..64 {
                    o[y] = (z[y] + e[y]).max(0.0);
                }
            }
        }
        for c in 0..m2 {
            // second layer
            let w = &self.w2[c * self.h1..];
            let mut z = [self.b2[c]; 14];
            for lo in (0..self.h1).step_by(64) {
                for n in 0..cn {
                    add64(&mut z[n], w, &o[n], lo..lo + 64);
                }
            }
            for n in 0..cn {
                let y = &mut y[n][c * 64..c * 64 + 64];
                for i in 0..64 {
                    y[i] = z[n][i].max(0.0);
                }
            }
        }
        for n in 0..cn {
            let mut top = [0f32; 64];
            if self.wm.is_empty() {
                top.copy_from_slice(&y[n][..64]);
            } else {
                let mut z = self.bm[0];
                add64(&mut z, &self.wm, &y[n], 0..self.h2);
                for i in 0..64 {
                    top[i] = z[i].max(0.0);
                }
            }
            let dot = |w: &[f32], b: f32| -> f64 {
                let mut v = [0f32; 8];
                for (p, q) in top.chunks_exact(8).zip(w.chunks_exact(8)) {
                    for i in 0..8 {
                        v[i] += p[i] * q[i];
                    }
                }
                (b + v.iter().sum::<f32>()) as f64
            };
            out.push(dot(&self.w3, self.b3));
            if !self.w4.is_empty() {
                more.push(dot(&self.w4, self.b4));
            }
        }
    }
}
enum Score {
    G(Gb),
    N(Mlp),
    T(Net3),
}
impl Score {
    fn read(p: &str) -> Score {
        if p.ends_with(".n3") || p.ends_with(".n4") {
            Score::T(Net3::read(p))
        } else if p.ends_with(".net") {
            Score::N(Mlp::read(p))
        } else {
            Score::G(Gb::read(p))
        }
    }
    #[inline]
    fn raw(&self, x: &[f32], g: &Hand, s: &State, o: &mut Vec<f64>) {
        self.raw2(x, g, s, o, &mut vec![])
    }
    /// Second output: what to add to each candidate if it had just been drawn; empty for habits without it.
    #[inline]
    fn raw2(&self, x: &[f32], g: &Hand, s: &State, o: &mut Vec<f64>, more: &mut Vec<f64>) {
        more.clear();
        match self {
            Score::G(m) => m.raw(x, o),
            Score::N(m) => m.raw(x, o),
            Score::T(m) => m.raw(x, g, s, o, more),
        }
    }
}
#[inline]
fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// One answer of the habit.  p: chance of discarding d from these 14 tiles, not yet saying which tile was drawn;
/// f[x]: extra factor if x was the drawn tile (a drawn tile is discarded more readily; when the discard leaves
/// tenpai, also the chance of riichi, or of not declaring); none: factor when there is no drawn tile (dealer's
/// first discard).
#[derive(Clone, Copy)]
struct Ask {
    p: f64,
    f: [f32; 34],
    none: f32,
}
struct Buf {
    x: Vec<f32>,
    c: Vec<u8>,
    s: Vec<i32>,
    z: Vec<f64>,
    e: Vec<f64>,
    memo: HashMap<u128, Ask>,
}
impl Buf {
    fn new() -> Buf {
        Buf {
            x: vec![],
            c: vec![],
            s: vec![],
            z: vec![],
            e: vec![],
            memo: HashMap::new(),
        }
    }
}
#[inline]
fn pack(h: &Hand) -> u128 {
    let mut o = 0u128;
    for k in 0..34 {
        o = o << 3 | h[k] as u128;
    }
    o
}
struct Habit {
    tab: Tab,
    cut: Score,
    ri: Score,
    k: [f64; 3],
    sharp: f64,
    even: f64,
    // even: power of the weights at resampling (1: by weight; below 1 keeps more hands that weigh little now); k:
    // chance that a tile is recorded as a hand discard although the same kind was drawn (usual, five, riichi tile);
    // sharp: factor on the score gaps, larger = more fixed play
}
impl Habit {
    /// Scores of the candidates, and what to add if each had just been drawn (zeros without that output).
    #[inline]
    fn cuts(&self, x: &[f32], g: &Hand, s: &State, z: &mut Vec<f64>, e: &mut Vec<f64>) {
        self.cut.raw2(x, g, s, z, e);
        if e.is_empty() {
            e.resize(z.len(), 0.0);
        }
        if self.sharp != 1.0 {
            for v in z.iter_mut().chain(e.iter_mut()) {
                *v *= self.sharp;
            }
        }
    }
    /// Chance of riichi when the discard leaves tenpai.  how: 0 tenpai just now; 1 already tenpai last turn without
    /// riichi, and the hand changes this turn; 2 already tenpai without riichi, and the drawn tile is discarded
    /// (older trees without this column treat the three alike).
    fn riichi(&self, x: &[f32], how: usize) -> f64 {
        let mut r = [0f32; F + 1];
        r[..F].copy_from_slice(x);
        r[F] = how as f32;
        match &self.ri {
            Score::G(m) => sigmoid(m.one(&r)),
            _ => panic!("the riichi habit must be a boosted-tree model"),
        }
    }
    /// 14 tiles and the public position: discard d, declaring riichi (said) or not.  tsumogiri: recorded as the tile
    /// just drawn.  Cases that cannot happen are not computed.
    fn chance(&self, g: &Hand, st: &State, d: u8, tsumogiri: bool, said: bool, b: &mut Buf) -> Ask {
        ASKED.fetch_add(1, Ordering::Relaxed);
        let mut o = Ask {
            p: 0.0,
            f: [1.0; 34],
            none: 1.0,
        };
        feats(&self.tab, g, st, &mut b.x, &mut b.c, &mut b.s);
        let i = match b.c.iter().position(|&k| k == d) {
            Some(i) => i,
            None => return o,
        };
        if b.s.iter().any(|&s| s == 0) && won(&self.tab, g) {
            return o;
        } // a concealed hand of 14 that is already complete does not discard
        if said && b.s[i] != 0 {
            return o;
        }
        self.cuts(&b.x, g, st, &mut b.z, &mut b.e);
        let top = b.z.iter().cloned().fold(f64::MIN, f64::max);
        let sum: f64 = b.z.iter().map(|z| (z - top).exp()).sum();
        o.p = (b.z[i] - top).exp() / sum;
        let mut r = [1.0; 3];
        if b.s[i] == 0 {
            let x = &b.x[i * F..(i + 1) * F];
            for (h, v) in r.iter_mut().enumerate() {
                if !(match h {
                    0 => !tsumogiri,
                    1 => !tsumogiri && (0..b.c.len()).any(|j| j != i && b.s[j] == 0),
                    _ => tsumogiri || g[d as usize] > 1,
                }) {
                    continue;
                }
                let y = self.riichi(x, h);
                *v = if said { y } else { 1.0 - y };
            }
        }
        for (j, &k) in b.c.iter().enumerate() {
            let more = b.e[j].exp();
            let w = if j == i { more } else { 1.0 };
            o.f[k as usize] = (w / (1.0 + (b.z[j] - top).exp() / sum * (more - 1.0))
                * r[if j == i {
                    2
                } else if b.s[j] == 0 {
                    1
                } else {
                    0
                }]) as f32;
        } // still tenpai without the drawn tile: it was tenpai since the last turn
        o.none = r[0] as f32;
        o
    }
    /// The same 14 tiles at the same discard are computed once.  Clear b.memo before another discard.
    fn once(&self, g: &Hand, u: &Turn, said: bool, b: &mut Buf) -> Ask {
        let k = pack(g);
        if let Some(&p) = b.memo.get(&k) {
            return p;
        }
        let p = self.chance(g, &u.st, u.d, u.tsumogiri, said, b);
        b.memo.insert(k, p);
        p
    }
    /// Chance that a tile is recorded as a hand discard although the same kind was drawn.
    #[inline]
    fn karagiri(&self, d: u8, said: bool) -> f64 {
        if said {
            self.k[2]
        } else if d == 4 || d == 13 || d == 22 {
            self.k[1]
        } else {
            self.k[0]
        }
    }
    /// Weight of one discard: h is the 13 tiles after it.  Which copy was discarded is counted copy by copy:
    /// tsumogiri, the drawn one (forced when it is the only copy); hand discard, any copy held, summed over the
    /// possible drawn tiles (came); the dealer's first discard has no drawn tile.
    fn turn(&self, a: &Ask, h: &Hand, u: &Turn, first: bool, said: bool) -> f64 {
        let n = h[u.d as usize] + 1;
        a.p * if u.tsumogiri {
            a.f[u.d as usize] as f64 * if n == 1 { 1.0 } else { 1.0 - self.karagiri(u.d, said) }
        } else if first && u.st.ctx[4] == 0 {
            a.none as f64 / n as f64
        } else {
            self.came(h, u.d, said, &a.f).iter().sum::<f64>() / n as f64
        }
    }
    /// For a hand discard, which of the 13 tiles left (h) was drawn: a weight for each kind, divided by 13; the
    /// same kind as the discard is a switch.  f: the habit's factor if this kind had been drawn.
    #[inline]
    fn came(&self, h: &Hand, d: u8, said: bool, f: &[f32; 34]) -> [f64; 34] {
        let mut o = [0.0; 34];
        for k in 0..34 {
            if h[k] > 0 {
                o[k] = f[k] as f64 / 13.0
                    * if k == d as usize {
                        self.karagiri(d, said) * (h[k] as f64 + 1.0)
                    } else {
                        h[k] as f64
                    };
            }
        }
        o
    }
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Rng {
        let mut r = Rng(s.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03);
        for _ in 0..4 {
            r.next();
        }
        r
    }
    #[inline]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D049BB133111EB);
        z ^ z >> 31
    }
    #[inline]
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    #[inline]
    fn below(&mut self, n: usize) -> usize {
        (self.f() * n as f64) as usize
    }
}

const FACT: [f64; 5] = [1.0, 1.0, 2.0, 6.0, 24.0];
fn choose(n: u8, k: u8) -> f64 {
    if k > n {
        0.0
    } else {
        FACT[n as usize] / FACT[k as usize] / FACT[(n - k) as usize]
    }
}

/// Draws tenpai 13-tile hands from the unseen tiles: four groups and a pair, then one tile removed; seven pairs
/// drawn separately.  Returns the hand and (true chance) / (chance of drawing it), up to a constant.
struct Prop {
    set: Vec<[usize; 3]>,
    qs: Vec<f64>,
    cs: Vec<f64>,
    qp: [f64; 34],
    cp: Vec<f64>,
    eps: f64,
    ct: Vec<[[f64; 2]; 7]>,
    // ct[k][p][s]: ways from kind k on to take p more pairs and s single tiles (counting copies); seven pairs are
    // drawn from it, exactly in proportion
}
impl Prop {
    fn new(u: &Hand) -> Prop {
        let mut set = vec![];
        let mut qs = vec![];
        for k in 0..34 {
            set.push([k, k, k]);
            qs.push(choose(u[k], 3));
        }
        for k in 0..27 {
            if k % 9 <= 6 {
                set.push([k, k + 1, k + 2]);
                qs.push(u[k] as f64 * u[k + 1] as f64 * u[k + 2] as f64);
            }
        }
        let mut qp = [0.0; 34];
        for k in 0..34 {
            qp[k] = choose(u[k], 2);
        }
        let (a, b): (f64, f64) = (qs.iter().sum(), qp.iter().sum());
        for x in &mut qs {
            *x /= a;
        }
        for x in &mut qp {
            *x /= b;
        }
        let cum = |v: &[f64]| -> Vec<f64> {
            let mut s = 0.0;
            v.iter()
                .map(|x| {
                    s += x;
                    s
                })
                .collect()
        };
        let mut ct = vec![[[0.0; 2]; 7]; 35];
        ct[34][0][0] = 1.0;
        for k in (0..34).rev() {
            for p in 0..7 {
                for s in 0..2 {
                    let mut x = ct[k + 1][p][s];
                    if u[k] >= 2 {
                        if p > 0 {
                            x += choose(u[k], 2) * ct[k + 1][p - 1][s];
                        }
                        if s > 0 {
                            x += u[k] as f64 * ct[k + 1][p][s - 1];
                        }
                    }
                    ct[k][p][s] = x;
                }
            }
        }
        let eps = if ct[0][6][1] > 0.0 { 0.1 } else { 0.0 };
        let (cs, cp) = (cum(&qs), cum(&qp));
        Prop {
            set,
            qs,
            cs,
            qp,
            cp,
            eps,
            ct,
        }
    }
    fn pick(c: &[f64], r: f64) -> usize {
        let r = r * c[c.len() - 1];
        c.partition_point(|&x| x <= r).min(c.len() - 1)
    }
    /// All ways to split a complete 14-tile hand into four groups and a pair, summing the chance of drawing each.
    /// ty: at one kind triplets first, then sequences, then the pair, so that no split is counted twice; last, rep:
    /// the last group taken and how many times in a row.
    fn parts(&self, h: &mut Hand, from: usize, ty: u8, left: u8, pair: bool, q: f64, last: usize, rep: f64) -> f64 {
        let mut k = from;
        while k < 34 && h[k] == 0 {
            k += 1;
        }
        if k == 34 {
            return if left == 0 && pair { 24.0 * q } else { 0.0 };
        }
        let ty = if k > from { 0 } else { ty };
        let mut o = 0.0;
        if ty == 0 && left > 0 && h[k] >= 3 {
            h[k] -= 3;
            o += self.parts(h, k, 0, left - 1, pair, q * self.qs[k], k, 1.0);
            h[k] += 3;
        }
        if ty <= 1 && left > 0 && k < 27 && k % 9 <= 6 && h[k + 1] > 0 && h[k + 2] > 0 {
            let i = 34 + suit(k) * 7 + k % 9;
            let rep = if i == last { rep + 1.0 } else { 1.0 };
            for x in 0..3 {
                h[k + x] -= 1;
            }
            o += self.parts(h, k, 1, left - 1, pair, q * self.qs[i] / rep, i, rep);
            for x in 0..3 {
                h[k + x] += 1;
            }
        }
        if !pair && h[k] >= 2 {
            h[k] -= 2;
            o += self.parts(h, k, 2, left, true, q * self.qp[k], last, rep);
            h[k] += 2;
        }
        o
    }
    fn draw(&self, t: &Tab, u: &Hand, r: &mut Rng) -> (Hand, f64) {
        loop {
            let mut h = [0u8; 34];
            if r.f() < self.eps {
                let (mut p, mut s) = (6, 1);
                for k in 0..34 {
                    if u[k] < 2 {
                        continue;
                    }
                    let mut x = r.f() * self.ct[k][p][s];
                    if p > 0 {
                        let y = choose(u[k], 2) * self.ct[k + 1][p - 1][s];
                        if x < y {
                            h[k] = 2;
                            p -= 1;
                            continue;
                        }
                        x -= y;
                    }
                    if s > 0 && x < u[k] as f64 * self.ct[k + 1][p][s - 1] {
                        h[k] = 1;
                        s -= 1;
                    }
                }
                if p + s > 0 {
                    continue;
                }
            } else {
                for _ in 0..4 {
                    for &k in &self.set[Prop::pick(&self.cs, r.f())] {
                        h[k] += 1;
                    }
                }
                h[Prop::pick(&self.cp, r.f())] += 2;
                if (0..34).any(|k| h[k] > u[k]) {
                    continue;
                }
                let mut n = r.below(14) as i32;
                for k in 0..34 {
                    n -= h[k] as i32;
                    if n < 0 {
                        h[k] -= 1;
                        break;
                    }
                }
            }
            return (h, self.weight(t, u, &h));
        }
    }
    fn weight(&self, t: &Tab, u: &Hand, h: &Hand) -> f64 {
        let (_, m, std, ct) = look(t, h, &index(h));
        let mut q = 0.0;
        let mut g = *h;
        if std == 0 {
            for w in 0..34 {
                if m >> w & 1 == 1 && h[w] < u[w] {
                    g[w] += 1;
                    q += g[w] as f64 / 14.0 * self.parts(&mut g, 0, 0, 4, false, 1.0, 99, 1.0);
                    g[w] -= 1;
                }
            }
        }
        q *= 1.0 - self.eps;
        let mut p = 1.0;
        for k in 0..34 {
            p *= choose(u[k], h[k]);
        }
        if ct == 0 && (0..34).all(|k| h[k] == 0 || u[k] >= 2) {
            q += self.eps * p / self.ct[0][6][1];
        }
        p / q
    }
}

struct Turn {
    st: State,
    d: u8,
    tsumogiri: bool,
}
struct Moment {
    pool: Hand,
    turns: Vec<Turn>,
}

fn resample(w: &[f64], n: usize, r: &mut Rng) -> Vec<usize> {
    let s: f64 = w.iter().sum();
    let step = s / n as f64;
    let mut at = r.f() * step;
    let mut o = Vec::with_capacity(n);
    let mut c = 0.0;
    for (i, &x) in w.iter().enumerate() {
        c += x;
        while at < c && o.len() < n {
            o.push(i);
            at += step;
        }
    }
    let end = w.iter().rposition(|&x| x > 0.0).unwrap_or(0);
    while o.len() < n {
        o.push(end);
    } // fill up only with entries that have weight
    o
}

const NONE: u8 = 255;
/// One kind drawn by weight.
fn drawn(w: &[f64; 34], r: &mut Rng) -> u8 {
    let s: f64 = w.iter().sum();
    let mut u = r.f() * s;
    let mut x = 0;
    for k in 0..34 {
        if w[k] > 0.0 {
            x = k;
            if u < w[k] {
                break;
            }
            u -= w[k];
        }
    }
    x as u8
}

/// Rebuild.  Returns the chance of each of the 34 kinds being waited on, and: distinct ancestors left, smallest
/// share of effective samples before a resampling, log of the total weight.
fn post(
    hb: &Habit,
    m: &Moment,
    first: usize,
    keep: usize,
    seed: u64,
    want: usize,
) -> ([f64; 34], [f64; 4], Vec<(Hand, [u8; 24])>) {
    let mut r = Rng::new(seed);
    let pr = Prop::new(&m.pool);
    let mut b = Buf::new();
    let t_end = m.turns.len();
    let last = &m.turns[t_end - 1];
    let mut hs: Vec<Hand> = Vec::with_capacity(first);
    let mut w: Vec<f64> = Vec::with_capacity(first);
    let mut wt: Vec<u64> = Vec::with_capacity(first);
    for _ in 0..first {
        let (h, q) = pr.draw(&hb.tab, &m.pool, &mut r);
        let mut g = h;
        g[last.d as usize] += 1;
        let p = if g[last.d as usize] > 4 {
            0.0
        } else {
            let a = hb.once(&g, last, true, &mut b);
            hb.turn(&a, &h, last, t_end == 1, true)
        };
        wt.push(look(&hb.tab, &h, &index(&h)).1);
        hs.push(h);
        w.push(p * q);
    }
    let mut z = (w.iter().sum::<f64>() / first as f64).ln();
    let mut least = 1.0f64;
    let mut anc: Vec<usize> = (0..first).collect();
    let fin0 = hs.clone();
    let mut xs: Vec<[u8; 24]> = vec![[NONE; 24]; first]; // xs: the tile drawn at each discard
    for t in (0..t_end).rev() {
        // hs are the 13 tiles after discard t+1; w already includes the chance of discard t+1
        let s: f64 = w.iter().sum();
        if !(s > 0.0) {
            return ([0.0; 34], [0.0, 0.0, f64::NEG_INFINITY, 0.0], vec![]);
        }
        if t == 0 {
            // first discard: for a hand discard pick the drawn tile; the dealer's first discard is a hand discard
            // without a drawn tile
            let x = &m.turns[0];
            if !x.tsumogiri && x.st.ctx[4] != 0 {
                for i in 0..hs.len() {
                    if w[i] == 0.0 {
                        continue;
                    }
                    let mut g = hs[i];
                    g[x.d as usize] += 1;
                    xs[i][0] = drawn(&hb.came(&hs[i], x.d, t_end == 1, &b.memo[&pack(&g)].f), &mut r);
                }
            }
            break;
        }
        let ess = s * s / w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64;
        least = least.min(ess);
        if env::var("DIAG").is_ok() {
            eprintln!(
                "  after discard {} ({})  effective {:.3} of {}  distinct hands {}",
                t + 1,
                if m.turns[t].tsumogiri { "tsumogiri" } else { "from hand" },
                ess,
                w.len(),
                {
                    let mut v: Vec<u128> = hs.iter().map(pack).collect();
                    v.sort_unstable();
                    v.dedup();
                    v.len()
                }
            );
        }
        if ess < 0.5 || w.len() != keep {
            // resample by weight^even and carry the weights, so that hands which only show up some discards earlier
            // (seven pairs, furiten) are not lost at once
            let q: Vec<f64> = if hb.even == 1.0 {
                w.clone()
            } else {
                w.iter().map(|x| x.powf(hb.even)).collect()
            };
            let all: f64 = q.iter().sum();
            let i = resample(&q, keep, &mut r);
            let v: Vec<f64> = i.iter().map(|&j| w[j] / q[j] * all / keep as f64).collect();
            hs = i.iter().map(|&j| hs[j]).collect();
            anc = i.iter().map(|&j| anc[j]).collect();
            xs = i.iter().map(|&j| xs[j]).collect();
            let c = s / v.iter().sum::<f64>();
            w = v.into_iter().map(|x| x * c).collect();
        }
        let (now, pre) = (&m.turns[t], &m.turns[t - 1]);
        let norm: f64 = w.iter().sum();
        let was = std::mem::take(&mut b.memo); // what was asked for each 14-tile hand at the discard just applied
        for i in 0..hs.len() {
            if w[i] == 0.0 {
                continue;
            }
            let h = &mut hs[i];
            if !now.tsumogiri {
                // hand discard: the drawn tile is one of the 13 tiles left
                let mut g = *h;
                g[now.d as usize] += 1;
                let x = drawn(&hb.came(h, now.d, t + 1 == t_end, &was[&pack(&g)].f), &mut r);
                xs[i][t] = x;
                g[x as usize] -= 1;
                *h = g;
            }
            let mut g = *h;
            g[pre.d as usize] += 1;
            w[i] *= if g[pre.d as usize] > 4 {
                0.0
            } else {
                let a = hb.once(&g, pre, false, &mut b);
                hb.turn(&a, h, pre, t == 1, false)
            };
        }
        z += (w.iter().sum::<f64>() / norm).ln();
    }
    let mut o = [0.0; 34];
    let s: f64 = w.iter().sum();
    for i in 0..w.len() {
        let mm = wt[anc[i]];
        for k in 0..34 {
            if mm >> k & 1 == 1 {
                o[k] += w[i] / s;
            }
        }
    }
    let some = if want > 0 {
        resample(&w, want, &mut r)
            .into_iter()
            .map(|i| (fin0[anc[i]], xs[i]))
            .collect()
    } else {
        vec![]
    };
    anc.sort_unstable();
    anc.dedup();
    (o, [anc.len() as f64, least, z, 0.0], some)
}

/// At least one copy of a waited tile is still unseen (a dead wait does not count).
#[inline]
fn live(w: u64, h: &Hand, pool: &Hand) -> bool {
    (0..34).any(|k| w >> k & 1 == 1 && h[k] < pool[k])
}
/// Tiles missing for j groups and p pairs.
fn need(t: &Tab, h: &Hand, j: usize, p: usize) -> u8 {
    let x = index(h);
    let a = merge(&t.s[x[0]], &t.s[x[1]]);
    let b = merge(&t.s[x[2]], &t.z[x[3]]);
    merge(&a, &b)[j + 5 * p]
}

/// Whether 14 tiles are complete (four groups and a pair, or seven pairs; thirteen orphans not counted).
fn won(t: &Tab, g: &Hand) -> bool {
    need(t, g, 4, 1) == 0 || g.iter().filter(|&&x| x == 2).count() == 7
}

/// Tile by tile: kind k, drawn before discard a (0: dealt), discarded at discard d (NONE: still held).
#[derive(Clone, Copy)]
struct It {
    k: u8,
    a: u8,
    d: u8,
}
struct Chain<'a> {
    hb: &'a Habit,
    m: &'a Moment,
    it: Vec<It>,
    memo: Vec<HashMap<u128, Ask>>,
    b: Buf,
    r: Rng,
}
impl<'a> Chain<'a> {
    /// From one rebuilt hand (last 13 tiles and the drawn tiles) work out when every copy came and left.
    fn new(hb: &'a Habit, m: &'a Moment, fin: &Hand, xs: &[u8; 24], seed: u64) -> Chain<'a> {
        let n = m.turns.len();
        let mut h = *fin;
        for t in (0..n).rev() {
            let u = &m.turns[t];
            if !u.tsumogiri {
                h[u.d as usize] += 1;
                if xs[t] != NONE {
                    h[xs[t] as usize] -= 1;
                }
            }
        }
        let mut it: Vec<It> = vec![];
        for k in 0..34 {
            for _ in 0..h[k] {
                it.push(It {
                    k: k as u8,
                    a: 0,
                    d: NONE,
                });
            }
        }
        let mut r = Rng::new(seed);
        for t in 0..n {
            let u = &m.turns[t];
            if u.tsumogiri {
                continue;
            }
            if xs[t] != NONE {
                it.push(It {
                    k: xs[t],
                    a: t as u8 + 1,
                    d: NONE,
                });
            }
            let v: Vec<usize> = (0..it.len())
                .filter(|&i| it[i].d == NONE && it[i].k == u.d && it[i].a != t as u8 + 1)
                .collect();
            let v = if v.is_empty() {
                (0..it.len()).filter(|&i| it[i].d == NONE && it[i].k == u.d).collect()
            } else {
                v
            };
            let i = v[r.below(v.len())];
            it[i].d = t as u8 + 1;
        }
        Chain {
            hb,
            m,
            it,
            memo: vec![HashMap::new(); n],
            b: Buf::new(),
            r,
        }
    }
    fn hand(&self) -> Hand {
        let mut h = [0u8; 34];
        for x in &self.it {
            if x.d == NONE {
                h[x.k as usize] += 1;
            }
        }
        h
    }
    /// The 14 tiles at discard t (from 1) and the drawn tile; swapped copies follow the kinds in `it`.
    fn at(&self, t: usize, it: &[It]) -> (Hand, u8) {
        let mut g = [0u8; 34];
        let mut x = NONE;
        let t8 = t as u8;
        for i in it {
            if i.a <= t8 && i.d >= t8 {
                g[i.k as usize] += 1;
                if i.a == t8 {
                    x = i.k;
                }
            }
        }
        let u = &self.m.turns[t - 1];
        if u.tsumogiri {
            g[u.d as usize] += 1;
        }
        (g, x)
    }
    /// Chance of discard t: this discard, riichi or not, which copy went, and whether drawn and discarded are the
    /// same kind.
    fn fac(&mut self, t: usize, g: &Hand, x: u8) -> f64 {
        let u = &self.m.turns[t - 1];
        let d = u.d as usize;
        if g[d] == 0 || g[d] > 4 {
            return 0.0;
        }
        let key = pack(g);
        let p = match self.memo[t - 1].get(&key) {
            Some(&p) => p,
            None => {
                let p = self
                    .hb
                    .chance(g, &u.st, u.d, u.tsumogiri, t == self.m.turns.len(), &mut self.b);
                self.memo[t - 1].insert(key, p);
                p
            }
        };
        let said = t == self.m.turns.len();
        let n = g[d] as f64;
        let k = self.hb.karagiri(u.d, said);
        p.p * if u.tsumogiri {
            p.f[d] as f64 * if g[d] == 1 { 1.0 } else { 1.0 - k }
        } else if x == NONE {
            p.none as f64 / n
        } else if x == u.d {
            if g[d] < 2 {
                0.0
            } else {
                p.f[d] as f64 * k / (n - 1.0)
            }
        } else {
            p.f[x as usize] as f64 / n
        }
    }
    /// Product of the chances of discards lo to hi, as a logarithm.
    fn like(&mut self, it: &[It], lo: usize, hi: usize) -> f64 {
        let mut s = 0.0;
        for t in (lo.max(1)..=hi).rev() {
            let (g, x) = self.at(t, it);
            let p = self.fac(t, &g, x);
            if p <= 0.0 {
                return f64::NEG_INFINITY;
            }
            s += p.ln();
        }
        s
    }
    /// Multiply the chances of the alternatives backwards from the last discard and drop those e^12 below the best
    /// (later factors are at most 1).
    fn thin(&mut self, mut alt: Vec<(Vec<It>, f64, u64, usize)>, n: usize) -> Vec<(Vec<It>, f64, u64, usize)> {
        for t in (1..=n).rev() {
            for x in alt.iter_mut() {
                if t >= x.3 {
                    let (g, d) = self.at(t, &x.0);
                    x.1 += self.fac(t, &g, d).max(1e-300).ln();
                }
            }
            let top = alt.iter().map(|x| x.1).fold(f64::MIN, f64::max);
            alt.retain(|x| x.1 > top - 12.0);
        }
        alt
    }
    /// Pairs of tiles whose removal leaves three groups and a pair (the waiting pattern), with the number of ways
    /// (counting copies).
    fn duos(&self, h: &Hand) -> (Vec<(usize, usize, f64)>, f64) {
        let mut v = vec![];
        let mut s = 0.0;
        let mut g = *h;
        for a in 0..34 {
            if h[a] == 0 {
                continue;
            }
            for b in a..34 {
                if h[b] == 0 || (a == b && h[a] < 2) || b - a > 2 || (b > a && (a >= 27 || a / 9 != b / 9)) {
                    continue;
                }
                g[a] -= 1;
                g[b] -= 1;
                if need(&self.hb.tab, &g, 3, 1) == 0 {
                    let c = if a == b {
                        h[a] as f64 * (h[a] - 1) as f64 / 2.0
                    } else {
                        h[a] as f64 * h[b] as f64
                    };
                    v.push((a, b, c));
                    s += c;
                }
                g[a] += 1;
                g[b] += 1;
            }
        }
        (v, s)
    }
    /// Tiles whose removal leaves four groups or six different pairs (a single wait or seven pairs).
    fn solos(&self, h: &Hand) -> (Vec<(usize, f64)>, f64) {
        let mut v = vec![];
        let mut s = 0.0;
        let mut g = *h;
        for a in 0..34 {
            if h[a] == 0 {
                continue;
            }
            g[a] -= 1;
            if need(&self.hb.tab, &g, 4, 0) == 0 || g.iter().all(|&x| x == 0 || x == 2) {
                v.push((a, h[a] as f64));
                s += h[a] as f64;
            }
            g[a] += 1;
        }
        (v, s)
    }
    fn find(&mut self, k: usize, not: &[usize]) -> usize {
        let v: Vec<usize> = (0..self.it.len())
            .filter(|&i| self.it[i].d == NONE && self.it[i].k as usize == k && !not.contains(&i))
            .collect();
        v[self.r.below(v.len())]
    }
    fn draw(&mut self, w: &[f64]) -> usize {
        let top = w.iter().cloned().fold(f64::MIN, f64::max);
        let p: Vec<f64> = w.iter().map(|x| (x - top).exp()).collect();
        let mut u = self.r.f() * p.iter().sum::<f64>();
        for i in 0..p.len() {
            if u < p[i] {
                return i;
            }
            u -= p[i];
        }
        p.iter().position(|&x| x > 0.0).unwrap()
    }
    fn rest(&self, not: &[usize]) -> Hand {
        let mut u = self.m.pool;
        for (i, x) in self.it.iter().enumerate() {
            if x.d == NONE && !not.contains(&i) {
                u[x.k as usize] -= 1;
            }
        }
        u
    }
    /// Change the waiting pattern (or the single tile): the rest stays, every possible wait pattern is tried with
    /// its chance; the waits of all alternatives are added to o by chance, and one of them is walked to.
    fn wait(&mut self, o: &mut [f64; 34]) {
        let h = self.hand();
        let n = self.m.turns.len();
        let (v, s) = self.duos(&h);
        let mut alt: Vec<(Vec<It>, f64, u64, usize)> = vec![];
        let old = self.it.clone();
        if s > 0.0 {
            let mut u = self.r.f() * s;
            let mut c = v[0];
            for x in &v {
                c = *x;
                if u < x.2 {
                    break;
                }
                u -= x.2;
            }
            let i = self.find(c.0, &[]);
            let j = self.find(c.1, &[i]);
            let rem = self.rest(&[i, j]);
            let mut base = h;
            base[c.0] -= 1;
            base[c.1] -= 1;
            let lo = old[i].a.min(old[j].a) as usize;
            for a in 0..34 {
                for b in a..34.min(a + 3) {
                    if rem[a] == 0 || rem[b] == 0 || (a == b && rem[a] < 2) || (b > a && (a >= 27 || a / 9 != b / 9)) {
                        continue;
                    }
                    let mut g = base;
                    g[a] += 1;
                    g[b] += 1;
                    let (sh, w, _, _) = look(&self.hb.tab, &g, &index(&g));
                    if sh != 0 || !live(w, &g, &self.m.pool) {
                        continue;
                    }
                    let many = self.duos(&g).1;
                    let mult = if a == b {
                        rem[a] as f64 * (rem[a] - 1) as f64
                    } else {
                        rem[a] as f64 * rem[b] as f64
                    };
                    for f in 0..if a == b || old[i].a == old[j].a { 1 } else { 2 } {
                        let mut it = old.clone();
                        it[i].k = if f == 0 { a } else { b } as u8;
                        it[j].k = if f == 0 { b } else { a } as u8;
                        let two = if a != b && old[i].a == old[j].a { 2.0 } else { 1.0 };
                        alt.push((it, (mult * two / many).ln(), w, lo));
                    }
                }
            }
        } else {
            let (v, s) = self.solos(&h);
            if s == 0.0 {
                let w = look(&self.hb.tab, &h, &index(&h)).1;
                for k in 0..34 {
                    if w >> k & 1 == 1 {
                        o[k] += 1.0;
                    }
                }
                return;
            }
            let mut u = self.r.f() * s;
            let mut c = v[0];
            for x in &v {
                c = *x;
                if u < x.1 {
                    break;
                }
                u -= x.1;
            }
            let i = self.find(c.0, &[]);
            let rem = self.rest(&[i]);
            let mut base = h;
            base[c.0] -= 1;
            let lo = old[i].a as usize;
            for a in 0..34 {
                if rem[a] == 0 {
                    continue;
                }
                let mut g = base;
                g[a] += 1;
                let (sh, w, _, _) = look(&self.hb.tab, &g, &index(&g));
                if sh != 0 || !live(w, &g, &self.m.pool) || self.duos(&g).1 > 0.0 {
                    continue;
                }
                let many = self.solos(&g).1;
                let mut it = old.clone();
                it[i].k = a as u8;
                alt.push((it, (rem[a] as f64 / many).ln(), w, lo));
            }
        }
        let mut alt = self.thin(alt, n);
        let w: Vec<f64> = alt.iter().map(|x| x.1).collect();
        let top = w.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = w.iter().map(|x| (x - top).exp()).sum();
        for x in &alt {
            let p = (x.1 - top).exp() / z;
            for k in 0..34 {
                if x.2 >> k & 1 == 1 {
                    o[k] += p;
                }
            }
        }
        let i = self.draw(&w);
        self.it = alt.swap_remove(i).0;
    }
    /// Change one group: the other 10 tiles are still one away from a win; the three copies keep their arrival
    /// times, matched by size.
    fn set(&mut self) {
        let h = self.hand();
        let n = self.m.turns.len();
        let sets = |h: &Hand, tab: &Tab| -> (Vec<([usize; 3], f64)>, f64) {
            let mut v = vec![];
            let mut s = 0.0;
            for a in 0..34 {
                for e in 0..2 {
                    let x = if e == 0 {
                        [a, a, a]
                    } else {
                        if a >= 27 || a % 9 > 6 {
                            continue;
                        }
                        [a, a + 1, a + 2]
                    };
                    let mut g = *h;
                    let mut ok = true;
                    for &k in &x {
                        if g[k] == 0 {
                            ok = false;
                            break;
                        }
                        g[k] -= 1;
                    }
                    if !ok || need(tab, &g, 3, 1) != 1 {
                        continue;
                    }
                    let c = if e == 0 {
                        let m = h[a] as f64;
                        m * (m - 1.0) * (m - 2.0) / 6.0
                    } else {
                        h[a] as f64 * h[a + 1] as f64 * h[a + 2] as f64
                    };
                    v.push((x, c));
                    s += c;
                }
            }
            (v, s)
        };
        let (v, s) = sets(&h, &self.hb.tab);
        if s == 0.0 {
            return;
        }
        let mut u = self.r.f() * s;
        let mut c = v[0].0;
        for x in &v {
            c = x.0;
            if u < x.1 {
                break;
            }
            u -= x.1;
        }
        let i = self.find(c[0], &[]);
        let j = self.find(c[1], &[i]);
        let l = self.find(c[2], &[i, j]);
        let mut slot = [i, j, l];
        if c[0] == c[2] {
            for a in 0..2 {
                let b = a + self.r.below(3 - a);
                slot.swap(a, b);
            }
        }
        let rem = self.rest(&slot);
        let mut base = h;
        for &k in &c {
            base[k] -= 1;
        }
        let old = self.it.clone();
        let lo = slot.iter().map(|&i| old[i].a).min().unwrap() as usize;
        let mut alt: Vec<(Vec<It>, f64, u64, usize)> = vec![];
        for a in 0..34 {
            for e in 0..2 {
                let (x, mult) = if e == 0 {
                    if rem[a] < 3 {
                        continue;
                    }
                    let m = rem[a] as f64;
                    ([a, a, a], m * (m - 1.0) * (m - 2.0) / 6.0)
                } else {
                    if a >= 27 || a % 9 > 6 || rem[a] == 0 || rem[a + 1] == 0 || rem[a + 2] == 0 {
                        continue;
                    }
                    ([a, a + 1, a + 2], rem[a] as f64 * rem[a + 1] as f64 * rem[a + 2] as f64)
                };
                let mut g = base;
                for &k in &x {
                    g[k] += 1;
                }
                if !live(look(&self.hb.tab, &g, &index(&g)).1, &g, &self.m.pool) {
                    continue;
                }
                let many = sets(&g, &self.hb.tab).1;
                let mut it = old.clone();
                for z in 0..3 {
                    it[slot[z]].k = x[z] as u8;
                }
                alt.push((it, (mult / many).ln(), 0, lo));
            }
        }
        let mut alt = self.thin(alt, n);
        let w: Vec<f64> = alt.iter().map(|x| x.1).collect();
        let i = self.draw(&w);
        self.it = alt.swap_remove(i).0;
    }
    /// Exchange the arrival times of two copies.
    fn when(&mut self) {
        let n = self.it.len();
        let (i, j) = (self.r.below(n), self.r.below(n));
        let (p, q) = (self.it[i], self.it[j]);
        if p.a == q.a || p.k == q.k && p.d == q.d {
            return;
        }
        if p.d != NONE && q.a >= p.d || q.d != NONE && p.a >= q.d {
            return;
        }
        let (lo, hi) = (p.a.min(q.a) as usize, p.a.max(q.a) as usize);
        let old = self.it.clone();
        let mut new = old.clone();
        new[i].a = q.a;
        new[j].a = p.a;
        let (x, y) = (self.like(&old, lo, hi), self.like(&new, lo, hi));
        if self.r.f().ln() < y - x {
            self.it = new;
        }
    }
}

/// Rebuild, then walk on from `chains` of the hands for `steps` steps, adding the whole distribution of waiting
/// patterns at every step.
fn post2(
    hb: &Habit,
    m: &Moment,
    first: usize,
    keep: usize,
    chains: usize,
    steps: usize,
    seed: u64,
) -> ([f64; 34], [f64; 4]) {
    let (_, e, some) = post(hb, m, first, keep, seed, chains);
    let mut o = [0.0; 34];
    let mut half = [[0.0; 34]; 2];
    let mut memo = vec![HashMap::new(); m.turns.len()];
    for (c, (h, xs)) in some.iter().enumerate() {
        let mut ch = Chain::new(hb, m, h, xs, seed ^ (c as u64 + 1) * 0x5851F42D4C957F2D);
        ch.memo = std::mem::take(&mut memo);
        for i in 0..steps {
            ch.wait(&mut half[c % 2]);
            if i + 1 < steps {
                ch.set();
                for _ in 0..8 {
                    ch.when();
                }
            }
        }
        memo = std::mem::take(&mut ch.memo);
    }
    let n = (some.len() * steps).max(1) as f64;
    let mut gap = 0.0;
    for k in 0..34 {
        o[k] = (half[0][k] + half[1][k]) / n;
        gap += (half[0][k] - half[1][k]).abs() * 2.0 / n / 34.0;
    }
    (o, [e[0], e[1], e[2], gap])
}

fn rd16(b: &[u8], p: &mut usize) -> i16 {
    let v = i16::from_le_bytes([b[*p], b[*p + 1]]);
    *p += 2;
    v
}
fn rd32(b: &[u8], p: &mut usize) -> u32 {
    let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
    *p += 4;
    v
}
fn rdh(b: &[u8], p: &mut usize) -> Hand {
    let mut h = [0u8; 34];
    h.copy_from_slice(&b[*p..*p + 34]);
    *p += 34;
    h
}
fn rds(b: &[u8], p: &mut usize) -> State {
    let (vis, dor) = (rdh(b, p), rdh(b, p));
    let mut ctx = [0i16; CTX];
    for c in ctx.iter_mut() {
        *c = rd16(b, p);
    }
    State {
        vis,
        dor,
        own: [0; 34],
        ctx,
    }
}
struct Cut {
    g: Hand,
    st: State,
    d: u8,
    tsumogiri: u8,
    said: u8,
    z: u8,
} // z: the tile just drawn (not recorded in early samples, then 0)
fn cuts(p: &str) -> Vec<Cut> {
    let b = fs::read(p).expect(p);
    let mut a = 0;
    let n = rd32(&b, &mut a);
    (0..n)
        .map(|_| {
            let g = rdh(&b, &mut a);
            let mut st = rds(&b, &mut a);
            st.own = rdh(&b, &mut a);
            let x = Cut {
                g,
                st,
                d: b[a],
                tsumogiri: b[a + 1],
                said: b[a + 2],
                z: b[a + 3],
            };
            a += 4;
            x
        })
        .collect()
}
fn moments(p: &str) -> Vec<Moment> {
    let b = fs::read(p).expect(p);
    let mut a = 0;
    let n = rd32(&b, &mut a);
    (0..n)
        .map(|_| {
            let t = rd16(&b, &mut a);
            let pool = rdh(&b, &mut a);
            let mut own = [0u8; 34];
            Moment {
                pool,
                turns: (0..t)
                    .map(|_| {
                        let mut st = rds(&b, &mut a);
                        st.own = own;
                        let x = Turn {
                            st,
                            d: b[a],
                            tsumogiri: b[a + 1] == 1,
                        };
                        own[x.d as usize] += 1;
                        a += 2;
                        x
                    })
                    .collect(),
            }
        })
        .collect()
}
fn wr(m: &Moment, o: &mut Vec<u8>) {
    o.extend((m.turns.len() as i16).to_le_bytes());
    o.extend(m.pool);
    for t in &m.turns {
        o.extend(t.st.vis);
        o.extend(t.st.dor);
        for c in t.st.ctx {
            o.extend(c.to_le_bytes());
        }
        o.push(t.d);
        o.push(t.tsumogiri as u8);
    }
}

/// Splits the work over threads and keeps the order.
fn spread<T: Send, G: Fn(usize) -> T + Sync>(n: usize, th: usize, say: bool, f: G) -> Vec<T> {
    let at = AtomicUsize::new(0);
    let t0 = Instant::now();
    let mut v: Vec<(usize, T)> = thread::scope(|s| {
        let hs: Vec<_> = (0..th)
            .map(|_| {
                s.spawn(|| {
                    let mut o = vec![];
                    loop {
                        let i = at.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        o.push((i, f(i)));
                        if say && i % 200 == 199 {
                            eprintln!("{} / {}  {:.0} s", i + 1, n, t0.elapsed().as_secs_f64());
                        }
                    }
                    o
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Play one hand: the player follows the habit, the others show one random tile each turn and nobody claims, until
/// the player declares riichi.  Returns the position and the true waits.  when: only a riichi at this discard (0:
/// any); a round in which the player draws a complete hand is dropped, and so are waits with no copy left for the
/// next player (the rebuilding skips them too).
fn world(hb: &Habit, seed: u64, when: usize) -> Option<(Moment, u64, [f64; 3])> {
    // last item: sum over discards of the chance of guessing it, sum of entropies (bits), number of discards
    let mut r = Rng::new(seed);
    let mut deck: Vec<u8> = (0..136).map(|i| (i / 4) as u8).collect();
    for i in 0..136 {
        let j = i + r.below(136 - i);
        deck.swap(i, j);
    }
    let mut at = 0;
    let mut take = |n: usize| -> Vec<u8> {
        at += n;
        deck[at - n..at].to_vec()
    };
    let ind = take(1)[0] as usize;
    let mut dor = [0u8; 34];
    dor[if ind < 27 {
        ind / 9 * 9 + (ind % 9 + 1) % 9
    } else if ind < 31 {
        27 + (ind - 26) % 4
    } else {
        31 + (ind - 30) % 3
    }] = 1;
    let mut h = [0u8; 34];
    for k in take(13) {
        h[k as usize] += 1;
    }
    let mine = take(14);
    let (rw, sw) = ((r.f() < 0.5) as i16, r.below(4) as i16);
    let mut vis = [0u8; 34];
    let mut own = [0u8; 34];
    vis[ind] += 1;
    let mut turns = vec![];
    let mut b = Buf::new();
    let mut know = [0.0; 3];
    for _ in 0..sw {
        vis[take(1)[0] as usize] += 1;
    }
    for t in 0..17i16 {
        if when > 0 && t as usize >= when {
            return None;
        }
        let x = take(1)[0];
        h[x as usize] += 1;
        if won(&hb.tab, &h) {
            return None;
        }
        let mut ctx = [0i16; CTX];
        ctx[0] = t + 1;
        ctx[1] = 69 - sw - 4 * t;
        ctx[2] = 1;
        ctx[3] = rw;
        ctx[4] = sw;
        ctx[7] = 250;
        let st = State { vis, dor, own, ctx };
        feats(&hb.tab, &h, &st, &mut b.x, &mut b.c, &mut b.s);
        hb.cuts(&b.x, &h, &st, &mut b.z, &mut b.e);
        let mut z = b.z.clone();
        if !(sw == 0 && t == 0) {
            let j = b.c.iter().position(|&k| k == x).unwrap();
            z[j] += b.e[j];
        } // the drawn kind gets its extra score; the dealer's first discard has no drawn tile
        let top = z.iter().cloned().fold(f64::MIN, f64::max);
        let p: Vec<f64> = z.iter().map(|z| (z - top).exp()).collect();
        let s: f64 = p.iter().sum();
        know[0] += 1.0 / s;
        know[1] -= p
            .iter()
            .map(|x| if *x > 0.0 { x / s * (x / s).log2() } else { 0.0 })
            .sum::<f64>();
        know[2] += 1.0;
        let mut u = r.f() * s;
        let mut i = 0;
        while i + 1 < p.len() && u >= p[i] {
            u -= p[i];
            i += 1;
        }
        let d = b.c[i];
        let how = if sw == 0 && t == 0 {
            0
        } else if d == x {
            2
        } else if b.s[b.c.iter().position(|&k| k == x).unwrap()] == 0 {
            1
        } else {
            0
        };
        let said = b.s[i] == 0 && r.f() < hb.riichi(&b.x[i * F..(i + 1) * F], how);
        // the drawn kind was discarded: tsumogiri when it is the only copy, now and then recorded as a hand discard
        // when another copy is held; the dealer's first discard counts as a hand discard
        let tsumogiri = d == x && !(sw == 0 && t == 0) && (h[d as usize] == 1 || r.f() >= hb.karagiri(d, said));
        h[d as usize] -= 1;
        vis[d as usize] += 1;
        own[d as usize] += 1;
        turns.push(Turn { st, d, tsumogiri });
        if said {
            if when > 0 && t as usize + 1 != when {
                return None;
            }
            let mut pool = [0u8; 34];
            for k in 0..34 {
                pool[k] = 4 - vis[k];
            }
            for &k in &mine {
                pool[k as usize] -= 1;
            }
            let w = look(&hb.tab, &h, &index(&h)).1;
            if !live(w, &h, &pool) {
                return None;
            }
            return Some((Moment { pool, turns }, w, know));
        }
        for _ in 0..3 {
            vis[take(1)[0] as usize] += 1;
        }
    }
    None
}

/// Small tile pool: with only a dozen or so unseen tiles, every tenpai hand and every drawn tile at every hand
/// discard is enumerated and the chances added.
fn exact(hb: &Habit, m: &Moment) -> [f64; 34] {
    fn hands(k: usize, left: i32, u: &Hand, h: &mut Hand, o: &mut Vec<Hand>) {
        if left == 0 {
            o.push(*h);
            return;
        }
        if k == 34 {
            return;
        }
        for n in 0..=(u[k] as i32).min(left) {
            h[k] = n as u8;
            hands(k + 1, left - n, u, h, o);
        }
        h[k] = 0;
    }
    fn back(hb: &Habit, m: &Moment, t: usize, h: &Hand, b: &mut Buf) -> f64 {
        // h is the hand after discard t+1: the sum of all chances from this discard back
        let now = &m.turns[t];
        let mut g = *h;
        g[now.d as usize] += 1;
        if g[now.d as usize] > 4 {
            return 0.0;
        }
        let said = t + 1 == m.turns.len();
        let a = hb.chance(&g, &now.st, now.d, now.tsumogiri, said, b);
        let p = hb.turn(&a, h, now, t == 0, said);
        if p == 0.0 || t == 0 {
            return p;
        }
        if now.tsumogiri {
            return p * back(hb, m, t - 1, h, b);
        }
        let v = hb.came(h, now.d, said, &a.f);
        let p = a.p / g[now.d as usize] as f64;
        let mut o = 0.0;
        for x in 0..34 {
            if v[x] > 0.0 {
                let mut e = g;
                e[x] -= 1;
                o += v[x] * back(hb, m, t - 1, &e, b);
            }
        }
        p * o
    }
    let mut o = vec![];
    hands(0, 13, &m.pool, &mut [0; 34], &mut o);
    let mut b = Buf::new();
    let mut v = [0.0; 34];
    let mut s = 0.0;
    for h in &o {
        let (sh, w, _, _) = look(&hb.tab, h, &index(h));
        if sh != 0 || !live(w, h, &m.pool) {
            continue;
        }
        let mut p = 1.0;
        for k in 0..34 {
            p *= choose(m.pool[k], h[k]);
        }
        p *= back(hb, m, m.turns.len() - 1, h, &mut b);
        s += p;
        for k in 0..34 {
            if w >> k & 1 == 1 {
                v[k] += p;
            }
        }
    }
    for x in &mut v {
        *x /= s;
    }
    v
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let command = COMMANDS.iter().find(|c| a.get(1).is_some_and(|name| name == c.0));
    if command.map_or(true, |c| a.len() - 2 < c.1.matches('<').count()) {
        usage(command);
    }
    let num = |i: usize| -> usize { a[i].parse().expect("a number") };
    let t0 = Instant::now();
    let tab = || Tab {
        s: table(9, true),
        z: table(7, false),
        bs: blocks(9, true),
        bz: blocks(7, false),
    };
    let karagiri: [f64; 3] = env::var("KARAGIRI").ok().map_or([0.115, 0.289, 0.811], |x| {
        let v: Vec<f64> = x.split(',').map(|y| y.parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    }); // default: measured on human games
    let even: f64 = env::var("EVEN").ok().map_or(1.0, |x| x.parse().unwrap());
    let sharp: f64 = env::var("SHARP").ok().map_or(1.0, |x| x.parse().unwrap());
    let load = |c: &str, r: &str| Habit {
        tab: tab(),
        cut: Score::read(c),
        ri: Score::read(r),
        k: karagiri,
        sharp,
        even,
    };
    match a[1].as_str() {
        "feat" => {
            let q = cuts(&a[2]);
            let t = tab();
            eprintln!("{} problems, tables {:.1} s", q.len(), t0.elapsed().as_secs_f64());
            // computed and written piece by piece to save memory
            let mut w: Vec<fs::File> = [".x", ".n", ".y", ".s"]
                .iter()
                .map(|e| fs::File::create(format!("{}{}", a[3], e)).unwrap())
                .collect();
            let jobs = q.len().div_ceil(4000);
            for lo in (0..jobs).step_by(60) {
                let out = spread(60.min(jobs - lo), num(4), false, |j| {
                    let j = lo + j;
                    let (mut x, mut n, mut y, mut sh) =
                        (Vec::<u8>::new(), Vec::<u8>::new(), Vec::<u8>::new(), Vec::<u8>::new());
                    let mut b = Buf::new();
                    for c in &q[j * 4000..((j + 1) * 4000).min(q.len())] {
                        feats(&t, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                        x.extend(f32s(&b.x));
                        n.push(b.c.len() as u8);
                        let i =
                            b.c.iter()
                                .position(|&k| k == c.d)
                                .expect("the actual discard is not in the hand");
                        y.push(i as u8);
                        sh.push(b.s[i] as u8);
                    }
                    [x, n, y, sh]
                });
                for v in &out {
                    for i in 0..4 {
                        w[i].write_all(&v[i]).unwrap();
                    }
                }
            }
            println!(
                "{} problems, {} columns, {:.1} s",
                q.len(),
                F,
                t0.elapsed().as_secs_f64()
            );
        }
        "ten" => {
            let q = cuts(&a[2]);
            let t = tab();
            let odd = AtomicUsize::new(0); // riichi on thirteen orphans is not used, only counted
            let out = spread(q.len().div_ceil(4000), num(4), false, |j| {
                let (mut x, mut y) = (Vec::<u8>::new(), Vec::<u8>::new());
                let mut b = Buf::new();
                for c in &q[j * 4000..((j + 1) * 4000).min(q.len())] {
                    feats(&t, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                    let i =
                        b.c.iter()
                            .position(|&k| k == c.d)
                            .expect("the actual discard is not in the hand");
                    if b.s[i] == 0 {
                        let how = if c.st.ctx[0] == 1 && c.st.ctx[4] == 0 {
                            0
                        } else if c.d == c.z {
                            2
                        } else if b.s[b
                            .c
                            .iter()
                            .position(|&k| k == c.z)
                            .expect("the drawn tile was not recorded")]
                            == 0
                        {
                            1
                        } else {
                            0
                        };
                        x.extend(f32s(&b.x[i * F..(i + 1) * F]));
                        x.extend(f32s(&[how as f32]));
                        y.push(c.said);
                    } else if c.said == 1 {
                        odd.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (x, y)
            });
            let (mut x, mut y) = (vec![], vec![]);
            for v in out {
                x.extend(v.0);
                y.extend(v.1);
            }
            println!(
                "{} discards, {} leave tenpai, {} riichi, {} thirteen-orphan riichi skipped, {:.1} s",
                q.len(),
                y.len(),
                y.iter().map(|&v| v as usize).sum::<usize>(),
                odd.load(Ordering::Relaxed),
                t0.elapsed().as_secs_f64()
            );
            fs::write(format!("{}.x", a[3]), x).unwrap();
            fs::write(format!("{}.y", a[3]), y).unwrap();
        }
        "same" => {
            // check: look_all agrees with look computed hand by hand
            let q = cuts(&a[2]);
            let t = tab();
            let mut e = vec![];
            let (mut n, mut bad) = (0, 0);
            for c in q.iter().take(num(3)) {
                let ix = index(&c.g);
                look_all(&t, &c.g, &ix, &mut e);
                let mut h = c.g;
                let mut j = 0;
                for k in 0..34 {
                    if h[k] == 0 {
                        continue;
                    }
                    h[k] -= 1;
                    let w = look(&t, &h, &index(&h));
                    let v = e[j];
                    bad += ((v.0, v.1, v.2, v.3, v.4) != (k, w.0, w.1, w.2, w.3)) as usize;
                    n += 1;
                    j += 1;
                    h[k] += 1;
                }
            }
            println!("{} candidates, {} differ", n, bad);
        }
        "bench" => {
            // how long each step takes
            let q = cuts(&a[2]);
            let hb = load(&a[3], &a[4]);
            let q = &q[..num(5)];
            let mut b = Buf::new();
            let mut s = 0.0;
            let n = q.len() as f64;
            let t1 = Instant::now();
            let mut e = vec![];
            for c in q {
                look_all(&hb.tab, &c.g, &index(&c.g), &mut e);
                s += e.len() as f64;
            }
            let d1 = t1.elapsed();
            let t1 = Instant::now();
            for c in q {
                feats(&hb.tab, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                s += b.x[0] as f64;
            }
            let d2 = t1.elapsed();
            let t1 = Instant::now();
            let mut m = 0;
            for c in q {
                feats(&hb.tab, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                hb.cuts(&b.x, &c.g, &c.st, &mut b.z, &mut b.e);
                s += b.z[0];
                m += b.z.len();
            }
            let d3 = t1.elapsed();
            let t1 = Instant::now();
            for c in q {
                feats(&hb.tab, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                s += hb.riichi(&b.x[..F], 0);
            }
            let d4 = t1.elapsed();
            let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / n;
            println!(
                "shanten {:.1}  features {:.1}  with the network {:.1} ({:.1} tiles per problem) \
                  with riichi trees {:.1} microseconds {}",
                us(d1),
                us(d2),
                us(d3),
                m as f64 / n,
                us(d4),
                (s as i64) % 2
            );
        }
        "raw" => {
            // check: tree scores equal LightGBM's own
            let b = fs::read(&a[2]).unwrap();
            let x: Vec<f32> = b
                .chunks_exact(4)
                .take(num(5) * F)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut o = vec![];
            let s = Score::read(&a[3]);
            let mut y = vec![];
            let none = State {
                vis: [0; 34],
                dor: [0; 34],
                own: [0; 34],
                ctx: [0; CTX],
            };
            for r in x.chunks_exact(F) {
                s.raw(r, &[0; 34], &none, &mut y);
                o.push(y[0]);
            }
            /* one row at a time: the small network multiplies the columns shared within a problem only once, so rows of
            different problems must not be batched */
            fs::write(&a[4], o.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            println!("{} rows, {:.2} s", o.len(), t0.elapsed().as_secs_f64());
        }
        "each" => {
            // check: candidates of one problem scored together equal those scored one row at a time
            let q = cuts(&a[2]);
            let hb = load(&a[3], &a[4]);
            let mut b = Buf::new();
            let mut y = vec![];
            let mut w = 0.0f64;
            for c in q.iter().take(num(5)) {
                feats(&hb.tab, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                hb.cut.raw(&b.x, &c.g, &c.st, &mut b.z);
                for (j, r) in b.x.chunks_exact(F).enumerate() {
                    hb.cut.raw(r, &c.g, &c.st, &mut y);
                    w = w.max((y[0] - b.z[j]).abs());
                }
            }
            println!("together against one by one, largest difference {:.1e}", w);
        }
        "probe" => {
            // check: scores of the candidates of the first problems, written for comparison with another implementation
            let q = cuts(&a[2]);
            let hb = load(&a[3], &a[4]);
            let mut b = Buf::new();
            let mut o: Vec<f32> = vec![];
            for c in q.iter().take(num(6)) {
                feats(&hb.tab, &c.g, &c.st, &mut b.x, &mut b.c, &mut b.s);
                hb.cut.raw2(&b.x, &c.g, &c.st, &mut b.z, &mut b.e);
                if b.e.is_empty() {
                    o.extend(b.z.iter().map(|&z| z as f32));
                } else {
                    o.extend(b.z.iter().zip(&b.e).flat_map(|(&z, &e)| [z as f32, e as f32]));
                }
            }
            fs::write(&a[5], f32s(&o)).unwrap();
            println!("{} tiles", o.len());
        }
        "score" => {
            let q = cuts(&a[2]);
            let hb = load(&a[3], &a[4]);
            let v = spread(q.len(), num(6), false, |i| {
                let c = &q[i];
                let mut b = Buf::new();
                let p = hb.chance(&c.g, &c.st, c.d, c.tsumogiri == 1, c.said == 1, &mut b);
                let p = p.p
                    * if c.st.ctx[0] == 1 && c.st.ctx[4] == 0 {
                        p.none
                    } else {
                        p.f[c.z as usize]
                    } as f64;
                let mut top = 0;
                for j in 0..b.z.len() {
                    if b.z[j] > b.z[top] {
                        top = j;
                    }
                }
                [p as f32, (b.c.get(top) == Some(&c.d)) as i32 as f32, c.tsumogiri as f32]
            });
            fs::write(&a[5], f32s(&v.concat())).unwrap();
            println!("{} problems, {:.1} s", q.len(), t0.elapsed().as_secs_f64());
        }
        "post" => {
            let mut q = moments(&a[2]);
            if let Some(n) = a.get(10) {
                q.truncate(n.parse().unwrap());
            }
            let hb = load(&a[3], &a[4]);
            let (first, keep, seed) = (num(7), num(8), num(9) as u64);
            let ev = |k: &str| env::var(k).ok().map_or(0usize, |x| x.parse().unwrap());
            let (chains, steps) = (ev("CHAINS"), ev("STEPS"));
            let v = spread(q.len(), num(6), true, |i| {
                let sd = seed.wrapping_mul(1_000_003).wrapping_add(i as u64);
                let (o, e) = if chains > 0 {
                    post2(&hb, &q[i], first, keep, chains, steps, sd)
                } else {
                    let z = post(&hb, &q[i], first, keep, sd, 0);
                    (z.0, z.1)
                };
                let mut x: Vec<f32> = o.iter().map(|&y| y as f32).collect();
                x.extend(e.iter().map(|&y| y as f32));
                x
            });
            fs::write(&a[5], f32s(&v.concat())).unwrap();
            println!(
                "{} positions, {:.1} s, habit asked {} times each, {:.1} microseconds per call (per thread)",
                q.len(),
                t0.elapsed().as_secs_f64(),
                ASKED.load(Ordering::Relaxed) / q.len().max(1),
                t0.elapsed().as_secs_f64() * num(6) as f64 * 1e6 / ASKED.load(Ordering::Relaxed).max(1) as f64
            );
        }
        "sim" => {
            let hb = load(&a[2], &a[3]);
            let (want, seed) = (num(5), num(7) as u64);
            // TURNS: share of riichi at discards 1, 2, 3, ... (comma separated).  For every position the discard is
            // drawn first, then hands are played until the player declares at exactly that one
            let mut cum: Vec<f64> = env::var("TURNS")
                .ok()
                .map_or(vec![], |x| x.split(',').map(|y| y.parse().unwrap()).collect());
            for i in 1..cum.len() {
                cum[i] += cum[i - 1];
            }
            let v = spread(want, num(6), false, |i| {
                let base = seed.wrapping_mul(7919).wrapping_add(i as u64 * 1_000_000);
                let when = if cum.is_empty() {
                    0
                } else {
                    let u = Rng::new(base ^ 0xABCDEF).f() * cum[cum.len() - 1];
                    cum.partition_point(|&c| c <= u) + 1
                };
                let mut j = 0u64;
                loop {
                    if let Some(x) = world(&hb, base + j, when) {
                        return (x, j);
                    }
                    j += 1;
                    assert!(j < 1_000_000);
                }
            });
            let mut o = (want as u32).to_le_bytes().to_vec();
            let mut w = vec![];
            let mut tried = 0;
            let mut k = [0.0; 3];
            for ((m, z, e), j) in &v {
                wr(m, &mut o);
                w.extend(z.to_le_bytes());
                tried += j + 1;
                for i in 0..3 {
                    k[i] += e[i];
                }
            }
            // also a fixed-length file for learning a reading model: number of discards, 24 kinds, 24 tsumogiri
            // flags, what the next player can see (34), dora (34), the 16 state numbers of the last discard
            let mut f = vec![];
            for ((m, _, _), _) in &v {
                let n = m.turns.len();
                f.push(n as u8);
                for i in 0..24 {
                    f.push(if i < n { m.turns[i].d } else { 255 });
                }
                for i in 0..24 {
                    f.push((i < n && m.turns[i].tsumogiri) as u8);
                }
                for k in 0..34 {
                    f.push(4 - m.pool[k]);
                }
                f.extend(m.turns[n - 1].st.dor);
                for c in m.turns[n - 1].st.ctx {
                    f.extend(c.to_le_bytes());
                }
            }
            fs::write(format!("{}.flat", a[4]), f).unwrap();
            if env::var("FLAT").is_err() {
                fs::write(&a[4], o).unwrap();
            }
            fs::write(format!("{}.waits", a[4]), w).unwrap();
            println!(
                "{} hands, {} riichi; knowing the habit, each discard is guessed {:.1}% of the time, \
                 {:.2} bits left; riichi at discard {:.1} on average, {:.1} s",
                tried,
                want,
                100.0 * k[0] / k[2],
                k[1] / k[2],
                k[2] / want as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        "small" => {
            let hb = load(&a[2], &a[3]);
            let seed = num(5) as u64;
            let v = spread(num(4), num(6), false, |c| {
                let mut s = seed.wrapping_mul(7919).wrapping_add(c as u64 * 1_000_000);
                loop {
                    s += 1;
                    let Some((mut m, w, _)) = world(&hb, s, 0) else {
                        continue;
                    };
                    let teds = m.turns.iter().filter(|t| !t.tsumogiri).count();
                    if teds > 3 || m.turns.len() > 9 {
                        continue;
                    }
                    // cut the unseen tiles down to 18: keep one tenpai hand that fits and remove the others at random
                    let mut r = Rng::new(s ^ 77);
                    let keep = {
                        let p = Prop::new(&m.pool);
                        let mut h = [0u8; 34];
                        for _ in 0..5000 {
                            let x = p.draw(&hb.tab, &m.pool, &mut r).0;
                            if look(&hb.tab, &x, &index(&x)).1 & w != 0 {
                                h = x;
                                break;
                            }
                        }
                        h
                    };
                    if keep.iter().map(|&x| x as i32).sum::<i32>() != 13 {
                        continue;
                    }
                    loop {
                        let n: i32 = m.pool.iter().map(|&x| x as i32).sum();
                        if n <= 18 {
                            break;
                        }
                        let k = r.below(34);
                        if m.pool[k] > keep[k] {
                            m.pool[k] -= 1;
                        }
                    }
                    let e = exact(&hb, &m);
                    if !(e.iter().sum::<f64>() > 0.0) {
                        continue;
                    }
                    let runs: Vec<([f64; 34], f64)> = (0..12)
                        .map(|i| {
                            if let Ok(c) = env::var("CHAINS") {
                                {
                                    let e = |k: &str, d: usize| env::var(k).ok().map_or(d, |x| x.parse().unwrap());
                                    post2(
                                        &hb,
                                        &m,
                                        e("FIRST", 300),
                                        e("KEEP", 300),
                                        c.parse().unwrap(),
                                        e("STEPS", 1),
                                        s * 31 + i,
                                    )
                                }
                            } else {
                                let x = post(&hb, &m, 3000, 3000, s * 31 + i, 0);
                                (x.0, x.1)
                            }
                        })
                        .map(|x| (x.0, x.1[2]))
                        .collect();
                    let zt = runs.iter().map(|x| x.1).fold(f64::MIN, f64::max);
                    let zw: Vec<f64> = runs.iter().map(|x| (x.1 - zt).exp()).collect();
                    let zs: f64 = zw.iter().sum();
                    let mut far = 0.0f64;
                    let mut line = format!(
                        "hand discards {}  discards {}  seat wind {}  river {}  unseen {}  enumerated/rebuilt",
                        teds,
                        m.turns.len(),
                        m.turns[0].st.ctx[4],
                        m.turns
                            .iter()
                            .map(|x| format!("{}{}", x.d, if x.tsumogiri { "*" } else { "" }))
                            .collect::<Vec<_>>()
                            .join(" "),
                        (0..34)
                            .filter(|&k| m.pool[k] > 0)
                            .map(|k| format!("{}×{}", k, m.pool[k]))
                            .collect::<Vec<_>>()
                            .join(" ")
                    );
                    let (mut worst, mut chi, mut n) = (0.0f64, 0.0, 0usize);
                    for k in 0..34 {
                        if e[k] > 0.02 && e[k] < 0.98 {
                            let mean = runs.iter().map(|x| x.0[k]).sum::<f64>() / 12.0;
                            let heavy = runs.iter().zip(&zw).map(|(x, w)| x.0[k] * w / zs).sum::<f64>();
                            far = far.max((heavy - e[k]).abs());
                            let sd = (runs.iter().map(|x| (x.0[k] - mean).powi(2)).sum::<f64>() / 11.0 / 12.0).sqrt();
                            worst = worst.max((mean - e[k]).abs());
                            chi += ((mean - e[k]) / sd.max(1e-4)).powi(2);
                            n += 1;
                            line += &format!(" {}:{:.3}/{:.3}", k, e[k], mean);
                        }
                    }
                    line = format!(
                        "z^2 {:.1}  weighted difference {:.3}  {}",
                        chi / n.max(1) as f64,
                        far,
                        line
                    );
                    return (line, worst, chi, n, far);
                }
            });
            let (mut worst, mut chi, mut n) = (0.0f64, 0.0, 0);
            let (mut far, mut mid) = (0.0f64, vec![]);
            for x in &v {
                println!("{}", x.0);
                worst = worst.max(x.1);
                chi += x.2;
                n += x.3;
                far = far.max(x.4);
                mid.push((x.1, x.4));
            }
            let avg = |f: &dyn Fn(&(f64, f64)) -> f64| mid.iter().map(f).sum::<f64>() / mid.len() as f64;
            println!(
                "12 runs averaged: largest difference {:.4}, largest per pool on average {:.4}, \
                 mean squared difference {:.2} (about 1.2 expected); weighted by total weight: largest {:.4}, \
                 average {:.4}; {} numbers, {:.1} s",
                worst,
                avg(&|x| x.0),
                chi / n.max(1) as f64,
                far,
                avg(&|x| x.1),
                n,
                t0.elapsed().as_secs_f64()
            );
        }
        x => unreachable!("{x} is in COMMANDS"),
    }
}
