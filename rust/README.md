# Rust programs

| Crate | What it is | How it is used |
|---|---|---|
| `shape-kernel` | shanten, tile acceptance (ukeire), tenpai exchanges | `riichiaudit.tiles.shape` compiles it by itself with `rustc` on first use |
| `ukeire-census`, `ukeire-shapes` | brute-force census of all concealed 13-tile 1-shanten hands | compiled and run by `python -m riichiaudit.tiles.checks.recount_bounds` and `recount_shapes` |
| `habit` | reconstructs a riichi player's hand from playing habits | a command-line program, see below |

## Building `habit`

```bash
cd rust
cargo build --release -p habit          # target/release/habit
cargo build --release -p habit --features portable     # the same results without the AVX2 code
```

Cargo needs a linker: on Windows the Visual Studio build tools, or build under Linux or WSL. The program reads position
and habit files in its own binary formats and needs trained habit models; those of the tile-reading paper are in
[`../weights/habits/`](../weights/README.md#the-habit-models), with an example. Without arguments the program lists its
commands. Its two vector implementations (x86 AVX2 + FMA and plain Rust) give byte-identical results.
`cargo test --release -p habit` plays a few hands and rebuilds them.
