//! Runs the program with the habit models in weights/habits: a few riichi at the constructed table, then the hands
//! rebuilt from their discards.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn habit(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_habit"))
        .args(arguments)
        .output()
        .unwrap()
}

#[test]
fn rebuilt_hands_give_34_probabilities_and_4_diagnostics() {
    let weights = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights/habits");
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = |folder: &Path, name: &str| folder.join(name).to_str().unwrap().to_string();
    let (discard, riichi) = (path(&weights, "discard_habit.n4"), path(&weights, "riichi_habit.txt"));
    let table = path(folder, "table.bin");
    assert!(habit(&["sim", &discard, &riichi, &table, "4", "2", "1"])
        .status
        .success());
    let waits = fs::read(format!("{table}.waits")).unwrap();
    assert_eq!(waits.len(), 4 * 8);
    assert!(waits.chunks_exact(8).all(|w| w.iter().any(|&byte| byte != 0)));

    let answers = ["1", "3"].map(|threads| {
        let out = path(folder, &format!("answers-{threads}.f32"));
        let run = habit(&["post", &table, &discard, &riichi, &out, threads, "2048", "256", "1"]);
        assert!(run.status.success());
        fs::read(out).unwrap()
    });
    assert_eq!(
        answers[0], answers[1],
        "the number of threads must not change the answers"
    );
    let numbers: Vec<f32> = answers[0]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(numbers.len(), 4 * 38);
    for row in numbers.chunks_exact(38) {
        assert!(row[..34].iter().all(|p| (0.0..1.0001).contains(p)));
        assert!(
            row[..34].iter().sum::<f32>() > 0.999,
            "a tenpai hand waits on at least one kind"
        );
        assert!(row[34] >= 1.0 && row[35] > 0.0 && row[35] <= 1.0 && row[36].is_finite());
    }
}

#[test]
fn wrong_arguments_are_explained() {
    for (arguments, expected) in [
        (&[][..], "habit sim"),
        (&["unknown"][..], "habit sim"),
        (&["post", "positions.bin"][..], "habit post <positions>"),
    ] {
        let run = habit(arguments);
        assert_eq!(run.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&run.stderr).contains(expected));
    }
}
