//! Brute-force census of the concealed 13-tile hands at regular 1-shanten, with their shape rows.
//!
//! Every hand is visited once, up to three symmetries that cannot change a shanten, a draw count or a
//! shape row: permuting the three suits, mirroring a suit (rank r to 8 - r) and permuting the seven
//! honor kinds.  Each representative carries the exact number of hands in its orbit, so the weights add
//! up to the 98,521,596,000 hands of 13 tiles.  For every representative at structural regular
//! shanten one the program counts the effective kinds and copies by trying all 34 draws, searches
//! every decomposition for the saturated three-group atoms and for the shape rows, and counts the
//! hands whose draw count changes when the tenpai hand reached must have a winning tile not held.
//!
//! A row asks for a decomposition into two groups, a head, two incomplete groups and one extra tile in
//! which both incomplete groups are ryanmen (adjacent tiles of a suit, ranks 2 to 8) or kanchan (tiles
//! two ranks apart); bit 1 (R1): two ryanmen and the extra tile has the kind of a ryanmen tile; bit 2
//! (R2): two ryanmen and the extra tile has none of their kinds; bit 4 (R3): a ryanmen and a kanchan
//! X, X+2 with the extra tile X+4 or X-2; bit 8 (R4): two kanchan, one of them with that extra tile.
//!
//! The shanten comes from per-part profiles in the manner of the shanten kernel, rewritten for this
//! file; nothing is shared with `riichiaudit.tiles.ukeire_shapes`, whose numbers it recounts.
//!
//! The Python program that drives it compiles this file with `rustc` (on Windows with `--cfg bundled_linker` and
//! Rust's bundled linker); `cargo build` compiles an ordinary library.

#![cfg_attr(bundled_linker, no_std)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

#[cfg(bundled_linker)]
mod windows {
    // Rust's bundled linker can build this DLL without installing a Windows SDK.
    use core::alloc::{GlobalAlloc, Layout};
    use core::ffi::c_void;

    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn GetProcessHeap() -> *mut c_void;
        fn HeapAlloc(heap: *mut c_void, flags: u32, size: usize) -> *mut c_void;
        fn HeapFree(heap: *mut c_void, flags: u32, pointer: *mut c_void) -> i32;
        fn ExitProcess(code: u32) -> !;
    }

    #[allow(dead_code)]
    #[link(name = "msvcrt", kind = "raw-dylib")]
    extern "C" {
        fn memcpy();
        fn memmove();
        fn memset();
        fn strlen();
        fn memcmp();
    }

    #[allow(dead_code)]
    #[link(name = "vcruntime140", kind = "raw-dylib")]
    extern "C" {
        fn __CxxFrameHandler3();
    }

    #[no_mangle]
    static _fltused: i32 = 0;

    struct WindowsHeap;

    unsafe impl GlobalAlloc for WindowsHeap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if layout.align() > 16 {
                return core::ptr::null_mut();
            }
            HeapAlloc(GetProcessHeap(), 0, layout.size()).cast()
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if layout.align() > 16 {
                return core::ptr::null_mut();
            }
            HeapAlloc(GetProcessHeap(), 8, layout.size()).cast()
        }

        unsafe fn dealloc(&self, pointer: *mut u8, _layout: Layout) {
            HeapFree(GetProcessHeap(), 0, pointer.cast());
        }
    }

    #[global_allocator]
    static HEAP: WindowsHeap = WindowsHeap;

    #[panic_handler]
    fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
        unsafe { ExitProcess(86) }
    }

    #[no_mangle]
    pub extern "system" fn w1_t1_dll_main(_module: usize, _reason: u32, _reserved: usize) -> i32 {
        1
    }
}

const NEG: i8 = -100;
const POW5: [usize; 10] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125];
const NONE: u16 = 0xFFFF;
const KAPPA: usize = 20;
const LAMBDA: usize = 64;
const CELLS: usize = 4 * 3 * 16 * 16 * KAPPA * LAMBDA;
// Output layout (u64 words): shanten histogram, cells, counters.
// A cell is indexed by (most copies of one kind - 1, seven-pairs label, atom set, row bits, kinds, copies).
const SHANTEN_AT: usize = 0;
const CELLS_AT: usize = 16;
const COUNTERS_AT: usize = CELLS_AT + CELLS;
const OUT_LEN: usize = COUNTERS_AT + 16;

type Profile = [i8; 10];

// ------------------------------------------------------------------------------------------
// Part tables
// ------------------------------------------------------------------------------------------
// A decomposition summary (m complete groups, t incomplete groups, p head) is bit
// (m * 8 + t) * 2 + p of a u128.
fn part_bits(width: usize, sequences: bool) -> Vec<u128> {
    let size = POW5[width];
    let mut bits = vec![0u128; size];
    bits[0] = 1;
    let no_head: u128 = 0x5555_5555_5555_5555_5555_5555_5555_5555;
    for state in 1..size {
        let mut counts = [0usize; 9];
        let mut v = state;
        for c in counts.iter_mut().take(width) {
            *c = v % 5;
            v /= 5;
        }
        let n: usize = counts.iter().sum();
        if n > 14 {
            continue;
        }
        let first = counts.iter().position(|&c| c > 0).unwrap();
        let unit = POW5[first];
        let rest = state - unit;
        let mut b = bits[rest];
        let c = counts[first];
        if c >= 3 {
            b |= bits[rest - 2 * unit] << 16;
        }
        if c >= 2 {
            let sub = bits[rest - unit];
            b |= sub << 2;
            b |= (sub & no_head) << 1;
        }
        if sequences {
            let adjacent = first + 1 < width && counts[first + 1] > 0;
            let gap = first + 2 < width && counts[first + 2] > 0;
            if adjacent {
                b |= bits[rest - POW5[first + 1]] << 2;
            }
            if gap {
                b |= bits[rest - POW5[first + 2]] << 2;
            }
            if adjacent && gap {
                b |= bits[rest - POW5[first + 1] - POW5[first + 2]] << 16;
            }
        }
        bits[state] = b;
    }
    bits
}

fn profile_of(mut bits: u128) -> Profile {
    let mut best = [NEG; 10];
    while bits != 0 {
        let index = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let m = index / 16;
        let t = index / 2 % 8;
        let p = index % 2;
        if m > 4 {
            continue;
        }
        for c in m..=4 {
            let points = (2 * m + t.min(c - m) + p) as i8;
            let slot = c * 2 + p;
            if points > best[slot] {
                best[slot] = points;
            }
        }
    }
    best
}

struct Tables {
    suit: Vec<u16>,
    honor: Vec<u16>,
    profiles: Vec<Profile>,
}

impl Tables {
    fn new() -> Self {
        let mut ids: BTreeMap<Profile, u16> = BTreeMap::new();
        let mut profiles: Vec<Profile> = Vec::new();
        let mut build = |width: usize, sequences: bool| -> Vec<u16> {
            let bits = part_bits(width, sequences);
            let mut out = vec![NONE; bits.len()];
            for (state, &b) in bits.iter().enumerate() {
                if b == 0 {
                    continue;
                }
                let profile = profile_of(b);
                let next = profiles.len() as u16;
                let id = *ids.entry(profile).or_insert(next);
                if id == next {
                    profiles.push(profile);
                }
                out[state] = id;
            }
            out
        };
        let suit = build(9, true);
        let honor = build(7, false);
        Self { suit, honor, profiles }
    }
}

fn tables() -> &'static Tables {
    static STORAGE: AtomicPtr<Tables> = AtomicPtr::new(ptr::null_mut());
    let mut value = STORAGE.load(Ordering::Acquire);
    if value.is_null() {
        value = Box::into_raw(Box::new(Tables::new()));
        if let Err(already) = STORAGE.compare_exchange(ptr::null_mut(), value, Ordering::AcqRel, Ordering::Acquire) {
            unsafe {
                drop(Box::from_raw(value));
            }
            value = already;
        }
    }
    unsafe { &*value }
}

fn combine(a: &Profile, b: &Profile) -> Profile {
    let mut out = [NEG; 10];
    for c1 in 0..=4usize {
        for h1 in 0..2usize {
            let x = a[c1 * 2 + h1];
            if x < 0 {
                continue;
            }
            for c2 in 0..=(4 - c1) {
                for h2 in 0..(2 - h1) {
                    let y = b[c2 * 2 + h2];
                    if y < 0 {
                        continue;
                    }
                    let slot = (c1 + c2) * 2 + h1 + h2;
                    let v = x + y;
                    if v > out[slot] {
                        out[slot] = v;
                    }
                }
            }
        }
    }
    out
}

/// Structural value 2m + min(t, 4 - m) + p of a hand given by the profile ids of its four parts.
fn value_of(t: &Tables, ids: [u16; 4]) -> i8 {
    let ab = combine(&t.profiles[ids[0] as usize], &t.profiles[ids[1] as usize]);
    let sz = combine(&t.profiles[ids[2] as usize], &t.profiles[ids[3] as usize]);
    let all = combine(&ab, &sz);
    all[8].max(all[9])
}

fn codes_of(counts: &[u8; 34]) -> [usize; 4] {
    let mut codes = [0usize; 4];
    for (k, &c) in counts.iter().enumerate() {
        codes[k / 9] += c as usize * POW5[k % 9];
    }
    codes
}

fn ids_of(t: &Tables, codes: &[usize; 4]) -> [u16; 4] {
    [t.suit[codes[0]], t.suit[codes[1]], t.suit[codes[2]], t.honor[codes[3]]]
}

fn value_of_counts(t: &Tables, counts: &[u8; 34]) -> i8 {
    let ids = ids_of(t, &codes_of(counts));
    if ids.iter().any(|&i| i == NONE) {
        return NEG;
    }
    value_of(t, ids)
}

// ------------------------------------------------------------------------------------------
// Saturated decompositions
// ------------------------------------------------------------------------------------------
fn connected(a: u8, b: u8) -> bool {
    a == b || (a < 27 && b < 27 && a / 9 == b / 9 && (a as i32 - b as i32).abs() <= 2)
}

/// Row bits of one decomposition with two ryanmen / kanchan incomplete groups and the extra tile `e`.
/// An incomplete group is [first kind, second kind, type]: type 0 ryanmen, 1 kanchan, 2 anything else.
fn shapes_of(taatsu: &[[u8; 3]; 2], e: u8) -> u8 {
    if taatsu[0][2] == 2 || taatsu[1][2] == 2 {
        return 0;
    }
    let ryanmen = (taatsu[0][2] == 0) as u8 + (taatsu[1][2] == 0) as u8;
    let mut same_kind = false;
    let mut two_kanchan_shape = false;
    for g in taatsu.iter() {
        if g[2] == 0 {
            if g[0] == e || g[1] == e {
                same_kind = true;
            }
        } else if e < 27 && e / 9 == g[0] / 9 {
            let low = (g[0] % 9) as i32;
            let rank = (e % 9) as i32;
            if rank == low + 4 || rank == low - 2 {
                two_kanchan_shape = true;
            }
        }
    }
    if ryanmen == 2 {
        if same_kind {
            1
        } else {
            2
        }
    } else if ryanmen == 1 && two_kanchan_shape {
        4
    } else if ryanmen == 0 && two_kanchan_shape {
        8
    } else {
        0
    }
}

fn dfs(
    counts: &mut [u8; 34],
    mut i: usize,
    m: u8,
    t: u8,
    p: u8,
    f: u8,
    surplus: &mut [u8; 2],
    taatsu: &mut [[u8; 3]; 2],
    found: &mut u8,
    shapes: &mut u8,
) {
    while i < 34 && counts[i] == 0 {
        i += 1;
    }
    if i == 34 {
        if f == 2 && connected(surplus[0], surplus[1]) {
            return;
        }
        match (m, t, p, f) {
            (2, 2, 1, 1) => {
                *found |= 1;
                *shapes |= shapes_of(taatsu, surplus[0]);
            }
            (3, 0, 1, 2) => *found |= 2,
            (3, 1, 0, 2) => *found |= 4,
            (3, 2, 0, 0) => *found |= 8,
            _ => {}
        }
        return;
    }
    let c = counts[i];
    if f < 2 {
        counts[i] -= 1;
        surplus[f as usize] = i as u8;
        dfs(counts, i, m, t, p, f + 1, surplus, taatsu, found, shapes);
        counts[i] += 1;
    }
    if c >= 3 && m < 3 {
        counts[i] -= 3;
        dfs(counts, i, m + 1, t, p, f, surplus, taatsu, found, shapes);
        counts[i] += 3;
    }
    if c >= 2 {
        counts[i] -= 2;
        if t < 2 {
            taatsu[t as usize] = [i as u8, i as u8, 2];
            dfs(counts, i, m, t + 1, p, f, surplus, taatsu, found, shapes);
        }
        if p == 0 {
            dfs(counts, i, m, t, 1, f, surplus, taatsu, found, shapes);
        }
        counts[i] += 2;
    }
    if i < 27 {
        let r = i % 9;
        if r <= 7 && counts[i + 1] > 0 && t < 2 {
            counts[i] -= 1;
            counts[i + 1] -= 1;
            taatsu[t as usize] = [i as u8, (i + 1) as u8, if (1..=6).contains(&r) { 0 } else { 2 }];
            dfs(counts, i, m, t + 1, p, f, surplus, taatsu, found, shapes);
            counts[i] += 1;
            counts[i + 1] += 1;
        }
        if r <= 6 && counts[i + 2] > 0 && t < 2 {
            counts[i] -= 1;
            counts[i + 2] -= 1;
            taatsu[t as usize] = [i as u8, (i + 2) as u8, 1];
            dfs(counts, i, m, t + 1, p, f, surplus, taatsu, found, shapes);
            counts[i] += 1;
            counts[i + 2] += 1;
        }
        if r <= 6 && counts[i + 1] > 0 && counts[i + 2] > 0 && m < 3 {
            counts[i] -= 1;
            counts[i + 1] -= 1;
            counts[i + 2] -= 1;
            dfs(counts, i, m + 1, t, p, f, surplus, taatsu, found, shapes);
            counts[i] += 1;
            counts[i + 1] += 1;
            counts[i + 2] += 1;
        }
    }
}

/// (saturated three-group atoms and the complete atom, shape row bits) of a one-shanten hand.
fn atoms_and_shapes(counts: &[u8; 34]) -> (u8, u8) {
    let mut work = *counts;
    let mut surplus = [0u8; 2];
    let mut taatsu = [[0u8; 3]; 2];
    let mut found = 0u8;
    let mut shapes = 0u8;
    dfs(
        &mut work,
        0,
        0,
        0,
        0,
        0,
        &mut surplus,
        &mut taatsu,
        &mut found,
        &mut shapes,
    );
    (found, shapes)
}

// ------------------------------------------------------------------------------------------
// Draws
// ------------------------------------------------------------------------------------------
fn seven_pairs_label(counts: &[u8; 34]) -> usize {
    let kinds = counts.iter().filter(|&&c| c > 0).count() as i32;
    let pairs = counts.iter().filter(|&&c| c >= 2).count() as i32;
    let shanten = 6 - pairs + (7 - kinds).max(0);
    if shanten <= 0 {
        0
    } else if shanten == 1 {
        1
    } else {
        2
    }
}

fn orphan_shanten(counts: &[u8; 34]) -> i32 {
    let orphans = [0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
    let kinds = orphans.iter().filter(|&&k| counts[k] > 0).count() as i32;
    let pair = orphans.iter().any(|&k| counts[k] >= 2) as i32;
    13 - kinds - pair
}

/// True when the 13-tile hand is structurally tenpai and has a winning tile of which a copy is
/// not in the hand.
fn live_tenpai(t: &Tables, counts: &mut [u8; 34]) -> bool {
    if value_of_counts(t, counts) != 8 {
        return false;
    }
    for w in 0..34 {
        if counts[w] <= 3 {
            counts[w] += 1;
            let complete = value_of_counts(t, counts) == 9;
            counts[w] -= 1;
            if complete {
                return true;
            }
        }
    }
    false
}

/// Effective kinds and copies of a structurally one-shanten hand, in both senses.
fn draws(t: &Tables, counts: &[u8; 34]) -> (usize, usize, usize, usize) {
    let codes = codes_of(counts);
    let ids = ids_of(t, &codes);
    let mut kinds = 0;
    let mut copies = 0;
    let mut live_kinds = 0;
    let mut live_copies = 0;
    let held_four = counts.iter().any(|&c| c == 4);
    for k in 0..34 {
        if counts[k] >= 4 {
            continue;
        }
        let part = k / 9;
        let mut changed = ids;
        let code = codes[part] + POW5[k % 9];
        let id = if part == 3 { t.honor[code] } else { t.suit[code] };
        if id == NONE {
            continue;
        }
        changed[part] = id;
        if value_of(t, changed) != 8 {
            continue;
        }
        kinds += 1;
        copies += 4 - counts[k] as usize;
        // The tenpai hand reached can only be dead when some kind is held four times.
        let mut live = true;
        if held_four || counts[k] == 3 {
            live = false;
            let mut work = *counts;
            work[k] += 1;
            for d in 0..34 {
                if work[d] > 0 {
                    work[d] -= 1;
                    let ok = live_tenpai(t, &mut work);
                    work[d] += 1;
                    if ok {
                        live = true;
                        break;
                    }
                }
            }
        }
        if live {
            live_kinds += 1;
            live_copies += 4 - counts[k] as usize;
        }
    }
    (kinds, copies, live_kinds, live_copies)
}

// ------------------------------------------------------------------------------------------
// Census
// ------------------------------------------------------------------------------------------
struct Tally {
    out: *mut u64,
}

impl Tally {
    fn add(&mut self, at: usize, weight: u64) {
        unsafe {
            *self.out.add(at) += weight;
        }
    }
}

fn digits(mut state: usize, width: usize, counts: &mut [u8]) {
    for c in counts.iter_mut().take(width) {
        *c = (state % 5) as u8;
        state /= 5;
    }
}

fn reverse_code(state: usize, width: usize) -> usize {
    let mut v = state;
    let mut out = 0;
    for _ in 0..width {
        out = out * 5 + v % 5;
        v /= 5;
    }
    out
}

fn tile_total(mut state: usize, width: usize) -> usize {
    let mut n = 0;
    for _ in 0..width {
        n += state % 5;
        state /= 5;
    }
    n
}

fn factorial(n: u64) -> u64 {
    (1..=n).product()
}

fn process(t: &Tables, counts: &[u8; 34], codes: &[usize; 4], weight: u64, tally: &mut Tally) {
    let ids = ids_of(t, codes);
    let value = value_of(t, ids);
    tally.add(SHANTEN_AT + value as usize, weight);
    if value != 7 {
        return;
    }
    tally.add(COUNTERS_AT + 1, weight * (orphan_shanten(counts) <= 1) as u64);
    let label = seven_pairs_label(counts);
    let (atoms, shapes) = atoms_and_shapes(counts);
    let (atoms, shapes) = (atoms as usize, shapes as usize);
    if atoms == 0 {
        tally.add(COUNTERS_AT + 2, weight);
    }
    if shapes != 0 && atoms & 1 == 0 {
        tally.add(COUNTERS_AT + 4, weight);
    }
    let (k, c, lk, lc) = draws(t, counts);
    if k >= KAPPA || c >= LAMBDA {
        tally.add(COUNTERS_AT + 3, weight);
        return;
    }
    let most = *counts.iter().max().unwrap() as usize - 1;
    if (k, c) != (lk, lc) {
        tally.add(COUNTERS_AT + 5 + most, weight);
    }
    let cell = ((((most * 3 + label) * 16 + atoms) * 16 + shapes) * KAPPA + k) * LAMBDA + c;
    tally.add(CELLS_AT + cell, weight);
}

/// Run the whole census.  `out` must hold OUT_LEN zeroed words; returns the number of
/// representatives visited.
#[no_mangle]
pub unsafe extern "C" fn census(out: *mut u64, out_len: usize) -> u64 {
    if out_len < OUT_LEN {
        return 0;
    }
    let t = tables();
    let mut tally = Tally { out };
    // Reflection-canonical suit vectors by tile count.
    let mut by_n: Vec<Vec<u32>> = vec![Vec::new(); 14];
    for state in 0..POW5[9] {
        let n = tile_total(state, 9);
        if n <= 13 && state <= reverse_code(state, 9) {
            by_n[n].push(state as u32);
        }
    }
    // Honor patterns: sorted counts of the seven kinds, by tile count, with their orbit sizes.
    let mut honors: Vec<Vec<(usize, u64)>> = vec![Vec::new(); 14];
    for a in 0..5usize {
        for b in 0..=a {
            for c in 0..=b {
                for d in 0..=c {
                    for e in 0..=d {
                        for f in 0..=e {
                            for g in 0..=f {
                                let counts = [a, b, c, d, e, f, g];
                                let n: usize = counts.iter().sum();
                                if n > 13 {
                                    continue;
                                }
                                let mut code = 0;
                                let mut denominator = 1u64;
                                for v in 0..5usize {
                                    let m = counts.iter().filter(|&&x| x == v).count() as u64;
                                    denominator *= factorial(m);
                                }
                                for (i, &x) in counts.iter().enumerate() {
                                    code += x * POW5[i];
                                }
                                honors[n].push((code, factorial(7) / denominator));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut visited = 0u64;
    let mut total = 0u64;
    for n1 in 0..=13usize {
        for n2 in n1..=13 {
            for n3 in n2..=13 {
                if n1 + n2 + n3 > 13 {
                    break;
                }
                let nz = 13 - n1 - n2 - n3;
                for (i1, &x1) in by_n[n1].iter().enumerate() {
                    let w1 = if x1 as usize == reverse_code(x1 as usize, 9) {
                        1
                    } else {
                        2
                    };
                    let start2 = if n2 == n1 { i1 } else { 0 };
                    for (i2, &x2) in by_n[n2].iter().enumerate().skip(start2) {
                        let w2 = if x2 as usize == reverse_code(x2 as usize, 9) {
                            1
                        } else {
                            2
                        };
                        let start3 = if n3 == n2 { i2 } else { 0 };
                        for (i3, &x3) in by_n[n3].iter().enumerate().skip(start3) {
                            let w3 = if x3 as usize == reverse_code(x3 as usize, 9) {
                                1
                            } else {
                                2
                            };
                            let same12 = n1 == n2 && i1 == i2;
                            let same23 = n2 == n3 && i2 == i3;
                            let arrange: u64 = if same12 && same23 {
                                1
                            } else if same12 || same23 {
                                3
                            } else {
                                6
                            };
                            let suit_weight = arrange * w1 * w2 * w3;
                            let mut counts = [0u8; 34];
                            digits(x1 as usize, 9, &mut counts[0..9]);
                            digits(x2 as usize, 9, &mut counts[9..18]);
                            digits(x3 as usize, 9, &mut counts[18..27]);
                            for &(code, honor_weight) in &honors[nz] {
                                digits(code, 7, &mut counts[27..34]);
                                let weight = suit_weight * honor_weight;
                                visited += 1;
                                total += weight;
                                let codes = [x1 as usize, x2 as usize, x3 as usize, code];
                                process(t, &counts, &codes, weight, &mut tally);
                            }
                        }
                    }
                }
            }
        }
    }
    tally.add(COUNTERS_AT, total);
    visited
}

/// One hand: out = [value, kinds, copies, atoms, seven-pairs label, row bits, orphan shanten, 1 when
/// the live draw count differs from the structural one].
#[no_mangle]
pub unsafe extern "C" fn evaluate(counts: *const [u8; 34], out: *mut i64) {
    let t = tables();
    let counts = &*counts;
    let value = value_of_counts(t, counts);
    let mut row = [
        value as i64,
        0,
        0,
        0,
        seven_pairs_label(counts) as i64,
        0,
        orphan_shanten(counts) as i64,
        0,
    ];
    if value == 7 {
        let (k, c, lk, lc) = draws(t, counts);
        let (atoms, shapes) = atoms_and_shapes(counts);
        row[1] = k as i64;
        row[2] = c as i64;
        row[3] = atoms as i64;
        row[5] = shapes as i64;
        row[7] = ((k, c) != (lk, lc)) as i64;
    }
    for (i, v) in row.iter().enumerate() {
        *out.add(i) = *v;
    }
}

#[no_mangle]
pub extern "C" fn layout(which: usize) -> usize {
    match which {
        0 => SHANTEN_AT,
        1 => CELLS_AT,
        2 => COUNTERS_AT,
        3 => OUT_LEN,
        4 => KAPPA,
        5 => LAMBDA,
        _ => 0,
    }
}
