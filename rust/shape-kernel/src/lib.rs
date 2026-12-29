//! Shanten and effective draws of four-player hands, for high-volume feature extraction.
//!
//! Each suit state enumerates disjoint complete groups, incomplete groups and a head. Profiles
//! keep the maximum contribution at every possible group capacity. The three suits and the honors
//! are combined by splitting that capacity and giving the head to at most one part. The Python
//! tests compare the results with the pure-Python calculator and the `mahjong` package.
//!
//! `riichiaudit.tiles.shape` compiles this file with `rustc` on first use. On Windows it passes
//! `--cfg bundled_linker` and links with Rust's bundled linker, so that neither Visual Studio nor
//! the Windows SDK is needed; `cargo build` compiles an ordinary library instead.

#![cfg_attr(bundled_linker, no_std)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

#[cfg(bundled_linker)]
mod windows {
    // What the standard library would provide: an allocator and a panic handler.
    // HeapAlloc on 64-bit Windows guarantees 16-byte alignment. The table types
    // and alloc's B-tree nodes in this module have at most 8-byte alignment.
    use core::alloc::{GlobalAlloc, Layout};
    use core::ffi::c_void;

    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn GetProcessHeap() -> *mut c_void;
        fn HeapAlloc(heap: *mut c_void, flags: u32, size: usize) -> *mut c_void;
        fn HeapFree(heap: *mut c_void, flags: u32, pointer: *mut c_void) -> i32;
        fn ExitProcess(code: u32) -> !;
    }

    // Compiler-generated calls need these symbols even without std.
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

const POW5: [usize; 10] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125];
const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
const NO_HEAD_BITS: u64 = 0x0001_5555_5555_5555;
const GROUP_BITS: u64 = (1 << 40) - 1;
const TAATSU_BITS: u64 = (1 << 50) - 1 - (3 << 8) - (3 << 18) - (3 << 28) - (3 << 38) - (3 << 48);

fn options(width: usize, sequences: bool) -> Vec<u64> {
    let mut result = vec![0; POW5[width]];
    result[0] = 1;
    for state in 1..result.len() {
        let mut counts = [0; 9];
        let mut number = state;
        for count in &mut counts[..width] {
            *count = number % 5;
            number /= 5;
        }
        if counts.iter().sum::<usize>() > 14 {
            continue;
        }
        let first = counts.iter().position(|&x| x > 0).unwrap();
        let tile = POW5[first];
        let rest = state - tile;
        let mut bits = result[rest];
        if counts[first] >= 3 {
            bits |= (result[rest - 2 * tile] & GROUP_BITS) << 10;
        }
        if counts[first] >= 2 {
            let pair = result[rest - tile];
            bits |= (pair & TAATSU_BITS) << 2;
            bits |= (pair & NO_HEAD_BITS) << 1;
        }
        if sequences {
            let adjacent = first + 1 < width && counts[first + 1] != 0;
            let gap = first + 2 < width && counts[first + 2] != 0;
            if adjacent {
                bits |= (result[rest - POW5[first + 1]] & TAATSU_BITS) << 2;
            }
            if gap {
                bits |= (result[rest - POW5[first + 2]] & TAATSU_BITS) << 2;
            }
            if adjacent && gap {
                bits |= (result[rest - POW5[first + 1] - POW5[first + 2]] & GROUP_BITS) << 10;
            }
        }
        result[state] = bits;
    }
    result
}

fn profile(mut possible: u64) -> u64 {
    let mut best = [0; 10];
    while possible != 0 {
        let entry = possible.trailing_zeros() as usize;
        possible &= possible - 1;
        let complete = entry / 10;
        let incomplete = entry / 2 % 5;
        let head = entry % 2;
        for capacity in complete..=4 {
            let points = 2 * complete + incomplete.min(capacity - complete) + head;
            // Zero in the head half means there was no legal head choice.
            let slot = capacity + 5 * head;
            best[slot] = best[slot].max(points);
        }
    }
    best.iter()
        .enumerate()
        .fold(0u64, |p, (i, &v)| p | ((v as u64) << (4 * i)))
}

#[inline(always)]
fn at(profile: u64, capacity: usize, head: usize) -> i8 {
    ((profile >> (4 * (capacity + 5 * head))) & 15) as i8
}

#[inline(always)]
fn max_points(a: u64, b: u64, capacity: usize) -> (i8, i8) {
    let mut no_head = 0;
    let mut one_head = 0;
    for left in 0..=capacity {
        let right = capacity - left;
        let a0 = at(a, left, 0);
        let b0 = at(b, right, 0);
        let a1 = at(a, left, 1);
        let b1 = at(b, right, 1);
        no_head = no_head.max(a0 + b0);
        if a1 != 0 {
            one_head = one_head.max(a1 + b0);
        }
        if b1 != 0 {
            one_head = one_head.max(a0 + b1);
        }
    }
    (no_head, one_head)
}

struct Tables {
    suits: Vec<usize>,
    honors: Vec<usize>,
    pairs: Vec<u64>,
    n: usize,
}

impl Tables {
    fn new() -> Self {
        // Translate each distinct decomposition bitset to a profile only once.
        let suited = options(9, true);
        let honor = options(7, false);
        let mut by_configuration = BTreeMap::new();
        for &configuration in suited.iter().chain(&honor) {
            by_configuration
                .entry(configuration)
                .or_insert_with(|| profile(configuration));
        }
        let mut distinct = BTreeSet::new();
        for &p in by_configuration.values() {
            distinct.insert(p);
        }
        let profiles = distinct.into_iter().collect::<Vec<_>>();
        let ids = |states: Vec<u64>| {
            states
                .iter()
                .map(|p| profiles.binary_search(&by_configuration[p]).unwrap())
                .collect()
        };
        let n = profiles.len();
        let mut pairs = vec![0; n * n];
        for (i, &a) in profiles.iter().enumerate() {
            for (j, &b) in profiles.iter().enumerate().take(i + 1) {
                let mut combined = 0;
                for c in 0..=4 {
                    let (no_head, one_head) = max_points(a, b, c);
                    combined |= (no_head as u64) << (4 * c);
                    combined |= (one_head as u64) << (4 * (c + 5));
                }
                pairs[i * n + j] = combined;
                pairs[j * n + i] = combined;
            }
        }
        Self {
            suits: ids(suited),
            honors: ids(honor),
            pairs,
            n,
        }
    }
}

fn tables() -> &'static Tables {
    static STORAGE: AtomicPtr<Tables> = AtomicPtr::new(ptr::null_mut());
    let mut value = STORAGE.load(Ordering::Acquire);
    if value.is_null() {
        value = Box::into_raw(Box::new(Tables::new()));
        if let Err(already_initialized) =
            STORAGE.compare_exchange(ptr::null_mut(), value, Ordering::AcqRel, Ordering::Acquire)
        {
            unsafe {
                drop(Box::from_raw(value));
            }
            value = already_initialized;
        }
    }
    unsafe { &*value }
}

struct Shape<'a> {
    tables: &'a Tables,
    counts: [u8; 34],
    codes: [usize; 4],
    ids: [usize; 4],
    capacity: usize,
    kinds: i8,
    pairs: i8,
    orphan_kinds: i8,
    orphan_pairs: i8,
}

impl<'a> Shape<'a> {
    fn new(counts: [u8; 34], melds: usize) -> Self {
        let tables = tables();
        let mut shape = Self {
            tables,
            counts,
            codes: [0; 4],
            ids: [0; 4],
            capacity: 4 - melds,
            kinds: 0,
            pairs: 0,
            orphan_kinds: 0,
            orphan_pairs: 0,
        };
        for (i, &count) in counts.iter().enumerate() {
            shape.codes[i / 9] += count as usize * POW5[i % 9];
            shape.kinds += (count > 0) as i8;
            shape.pairs += (count > 1) as i8;
        }
        for &i in &ORPHANS {
            shape.orphan_kinds += (counts[i] > 0) as i8;
            shape.orphan_pairs += (counts[i] > 1) as i8;
        }
        for s in 0..4 {
            shape.refresh(s);
        }
        shape
    }

    #[inline(always)]
    fn refresh(&mut self, suit: usize) {
        let table = if suit == 3 {
            &self.tables.honors
        } else {
            &self.tables.suits
        };
        self.ids[suit] = table[self.codes[suit]];
    }

    #[inline(always)]
    fn change(&mut self, tile: usize, add: bool) {
        let old = self.counts[tile];
        let (new, delta) = if add { (old + 1, 1) } else { (old - 1, -1) };
        self.counts[tile] = new;
        let suit = tile / 9;
        let value = POW5[tile % 9];
        if add {
            self.codes[suit] += value
        } else {
            self.codes[suit] -= value
        };
        self.refresh(suit);
        if self.capacity == 4 {
            let low = old.min(new);
            self.kinds += (low == 0) as i8 * delta;
            self.pairs += (low == 1) as i8 * delta;
            if tile >= 27 || tile % 9 == 0 || tile % 9 == 8 {
                self.orphan_kinds += (low == 0) as i8 * delta;
                self.orphan_pairs += (low == 1) as i8 * delta;
            }
        }
    }

    #[inline(always)]
    fn shanten(&self) -> i8 {
        let [m, p, s, z] = self.ids;
        let (a, b) = (
            self.tables.pairs[m * self.tables.n + p],
            self.tables.pairs[s * self.tables.n + z],
        );
        let (no_head, one_head) = max_points(a, b, self.capacity);
        let standard = 2 * self.capacity as i8 - no_head.max(one_head);
        if self.capacity != 4 {
            return standard;
        }
        let seven_pairs = 6 - self.pairs + (7 - self.kinds).max(0);
        let orphans = 13 - self.orphan_kinds - (self.orphan_pairs > 0) as i8;
        standard.min(seven_pairs).min(orphans)
    }

    fn effective(&mut self, mut draws: u64, current: i8) -> u64 {
        let mut result = 0;
        while draws != 0 {
            let tile = draws.trailing_zeros() as usize;
            draws &= draws - 1;
            if self.counts[tile] == 4 {
                continue;
            }
            self.change(tile, true);
            if self.shanten() < current {
                result |= 1 << tile;
            }
            self.change(tile, false);
        }
        result
    }
}

// Callers supply exactly 34 uint8 counts (all at most 4) and masks restricted
// to the 34 tile types. Result arrays have exactly 34 entries, one per type.
#[no_mangle]
pub unsafe extern "C" fn evaluate(counts: *const [u8; 34], melds: usize) -> i8 {
    Shape::new(*counts, melds).shanten()
}

#[no_mangle]
pub unsafe extern "C" fn effective(counts: *const [u8; 34], melds: usize, draws: u64, current: i8) -> u64 {
    Shape::new(*counts, melds).effective(draws, current)
}

#[no_mangle]
pub unsafe extern "C" fn discards(
    counts: *const [u8; 34],
    melds: usize,
    mut legal: u64,
    draws: u64,
    scores: *mut [i8; 34],
    masks: *mut [u64; 34],
) -> i8 {
    let mut shape = Shape::new(*counts, melds);
    let legal_types = legal;
    let mut best = 20;
    while legal != 0 {
        let t = legal.trailing_zeros() as usize;
        legal &= legal - 1;
        if shape.counts[t] == 0 {
            continue;
        }
        shape.change(t, false);
        let value = shape.shanten();
        (*scores)[t] = value;
        best = best.min(value);
        shape.change(t, true);
    }
    if draws != 0 {
        legal = legal_types;
        while legal != 0 {
            let t = legal.trailing_zeros() as usize;
            legal &= legal - 1;
            if shape.counts[t] != 0 && (*scores)[t] == best {
                shape.change(t, false);
                (*masks)[t] = shape.effective(draws, best);
                shape.change(t, true);
            }
        }
    }
    best
}

/// All draw-discard exchanges which leave structural tenpai. The availability
/// of each physical copy and the scoring tests remain in the caller.
#[no_mangle]
pub unsafe extern "C" fn exchanges(counts: *const [u8; 34], melds: usize, out: *mut [u64; 34]) {
    let mut shape = Shape::new(*counts, melds);
    let present = shape
        .counts
        .iter()
        .enumerate()
        .fold(0, |set, (t, &n)| set | ((n > 0) as u64) << t);
    for draw in 0..34 {
        if shape.counts[draw] == 4 {
            continue;
        }
        shape.change(draw, true);
        let mut discards = present;
        let mut mask = 0;
        while discards != 0 {
            let t = discards.trailing_zeros() as usize;
            discards &= discards - 1;
            shape.change(t, false);
            if shape.shanten() == 0 {
                mask |= 1 << t;
            }
            shape.change(t, true);
        }
        (*out)[draw] = mask;
        shape.change(draw, false);
    }
}
