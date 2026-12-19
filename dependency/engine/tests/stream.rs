//! Streamed reading (learn::stream): a corpus read while it arrives chunk by chunk. It reads the
//! tokens asked for (repeating the stream when it ends) or once to its end, waits for a chunk
//! that is late, and a reading stopped or crashed and resumed from its snapshot ends exactly
//! like an uninterrupted one (on the CPU, bit for bit).
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use yendory_engine::learn::corpus::{Category, PretrainConfig, PretrainEvent, ReadingState};
use yendory_engine::learn::recovery::{Recovery, RecoveryEvery, Resume, Snapshot};
use yendory_engine::learn::stream::{pretrain_stream_with, ChunkSource, StreamPart};
use yendory_engine::{Bicameral, Config};

/// Six chunks of short stories; chunk 3 can be late.
struct Stories {
    delay: Option<Duration>,
}

fn chunk_docs(index: u64) -> Vec<String> {
    let names = ["Tom", "Lily", "Ben", "Mia", "Sam", "Anna"];
    let things = ["ball", "box", "hat", "kite", "cake"];
    (0..60u64)
        .map(|j| {
            let i = (index * 60 + j) as usize;
            let n = names[i % names.len()];
            let t = things[(i / 3) % things.len()];
            format!("{n} had a {t}. One day {n} lost the {t}. Then {n} found the {t} under a tree. ({i})")
        })
        .collect()
}

const CHUNKS: u64 = 6;

impl ChunkSource for Stories {
    fn id(&self) -> String {
        "stories v1".into()
    }
    fn chunk(&mut self, index: u64, _stop: &AtomicBool) -> Result<Option<Vec<String>>, String> {
        if index == 3 {
            if let Some(d) = self.delay {
                std::thread::sleep(d);
            }
        }
        Ok((index < CHUNKS).then(|| chunk_docs(index)))
    }
    fn total_bytes(&self) -> Option<u64> {
        Some((0..CHUNKS).flat_map(chunk_docs).map(|d| d.len() as u64 + 2).sum())
    }
}

fn parts(delay: Option<Duration>) -> Vec<StreamPart> {
    vec![StreamPart {
        name: "stories".into(),
        category: Category::General,
        share: 1.,
        stage: None,
        source: Box::new(Stories { delay }),
    }]
}

fn cfg() -> PretrainConfig {
    PretrainConfig {
        tokens: 12_000,
        batch_size: 4,
        window: 32,
        evaluations: 6,
        eval_windows: 8,
        min_loss_improvement: 0.,
        pool_chunks: 2,
        ..Default::default()
    }
}

fn start() -> Bicameral {
    let c = Config {
        d: 16,
        heads: 2,
        ff: 24,
        blocks: 2,
        split: 1,
        r1: 12,
        r2: 10,
        max_tokens: 32,
        ..Config::default()
    };
    Bicameral::with_config(c, 5)
}

struct Run {
    model: Bicameral,
    losses: Vec<(u64, f32, bool)>,
    tokens: u64,
    waited: bool,
    early_stop: bool,
    snapshots: Vec<(ReadingState, Bicameral, Bicameral, bool)>,
}

fn read(
    model: &Bicameral,
    cfg: &PretrainConfig,
    every: u64,
    resume: Option<Resume<ReadingState>>,
    stop_at: Option<u64>,
    delay: Option<Duration>,
) -> Result<Run, String> {
    let saved = RefCell::new(model.clone());
    let snapshots = RefCell::new(Vec::new());
    let waited = RefCell::new(false);
    let stop = AtomicBool::new(false);
    let mut on_snapshot = |s: Snapshot<'_, ReadingState>| {
        snapshots.borrow_mut().push((s.state.clone(), s.model.clone(), saved.borrow().clone(), s.stopped));
        Ok(())
    };
    let mut recovery = Recovery {
        every: RecoveryEvery { seconds: 0, steps: every },
        on_snapshot: Some(&mut on_snapshot),
        resume,
    };
    let r = pretrain_stream_with(
        model,
        parts(delay),
        cfg,
        &mut |e| match e {
            PretrainEvent::Batch { step, .. } if Some(*step) == stop_at => {
                stop.store(true, Ordering::Release)
            }
            PretrainEvent::Waiting { .. } => *waited.borrow_mut() = true,
            _ => {}
        },
        &mut |m| {
            *saved.borrow_mut() = m.clone();
            Ok(())
        },
        &stop,
        &mut recovery,
    )?;
    drop(recovery);
    Ok(Run {
        model: r.model,
        losses: r.evaluations.iter().map(|e| (e.step, e.held_out_loss, e.accepted)).collect(),
        tokens: r.tokens,
        waited: waited.into_inner(),
        early_stop: r.early_stop,
        snapshots: snapshots.into_inner(),
    })
}

fn same(a: &Bicameral, b: &Bicameral) -> bool {
    a.step == b.step
        && a.weights == b.weights
        && a.momentum == b.momentum
        && a.tokenizer.words() == b.tokenizer.words()
}

/// Characters in the stream (an upper bound for the tokens of one pass).
fn stream_chars() -> u64 {
    (0..CHUNKS).flat_map(chunk_docs).map(|d| d.len() as u64 + 2).sum()
}

#[test]
fn a_stream_is_read_for_the_tokens_asked_and_repeats_when_it_ends() {
    let r = read(&start(), &cfg(), 0, None, None, None).unwrap();
    assert!(r.losses.iter().any(|l| l.2), "a checkpoint was accepted");
    assert!(r.losses.first().unwrap().1 > r.losses.iter().map(|l| l.1).fold(f32::MAX, f32::min));
    assert_eq!(r.tokens, 12_000u64.div_ceil(4 * 32) * 4 * 32);
    assert!(!r.waited);
    // More tokens than the stream holds: it is read again from its start.
    let more = 2 * stream_chars();
    let r = read(&start(), &PretrainConfig { tokens: more, patience: 100, ..cfg() }, 0, None, None, None)
        .unwrap();
    assert_eq!(r.tokens, more.div_ceil(4 * 32) * 4 * 32);
}

#[test]
fn one_pass_reads_the_stream_once_to_its_end() {
    let cfg = PretrainConfig { one_pass: true, tokens: 0, patience: 100, ..cfg() };
    let r = read(&start(), &cfg, 0, None, None, None).unwrap();
    // Every training window once: fewer tokens than the stream's text, and the last training
    // was checked.
    let once = r.tokens;
    assert!(once > stream_chars() / 3 && once < stream_chars(), "{once} of {}", stream_chars());
    assert!(!r.early_stop);
    assert_eq!(r.losses.last().unwrap().0 * 4 * 32, once, "the last check is at the end of the data");
}

#[test]
fn a_late_chunk_makes_the_reading_wait_not_fail() {
    let r = read(&start(), &cfg(), 0, None, None, Some(Duration::from_millis(1500))).unwrap();
    let plain = read(&start(), &cfg(), 0, None, None, None).unwrap();
    assert!(r.waited, "the reading said it waited");
    assert!(same(&r.model, &plain.model), "waiting changes nothing");
}

#[test]
fn a_resumed_stream_ends_exactly_like_an_uninterrupted_one() {
    let m = start();
    for c in [cfg(), PretrainConfig { one_pass: true, tokens: 0, ..cfg() }] {
        let full = read(&m, &c, 15, None, None, None).unwrap();
        assert!(full.snapshots.len() >= 3, "{}", full.snapshots.len());
        for (state, working, saved, _) in &full.snapshots {
            assert_eq!(state.stream.len(), 1);
            let resumed = read(
                saved,
                &c,
                0,
                Some(Resume { state: state.clone(), model: working.clone(), extra: None }),
                None,
                None,
            )
            .unwrap();
            assert!(
                same(&resumed.model, &full.model),
                "resumed after step {} (one pass {})",
                state.step,
                c.one_pass
            );
            assert_eq!(resumed.losses, full.losses);
            assert_eq!(resumed.tokens, full.tokens);
        }
        // Stopped, then continued.
        let stopped = read(&m, &c, 0, None, Some(29), None).unwrap();
        let (state, working, saved, was_stopped) = stopped.snapshots.last().cloned().unwrap();
        assert!(was_stopped && state.step == 29);
        let resumed =
            read(&saved, &c, 0, Some(Resume { state, model: working, extra: None }), None, None).unwrap();
        assert!(same(&resumed.model, &full.model));
    }
}

#[test]
fn another_stream_or_other_settings_are_refused_on_resume() {
    let m = start();
    let full = read(&m, &cfg(), 15, None, None, None).unwrap();
    let (state, working, saved, _) = full.snapshots[0].clone();
    let other = PretrainConfig { learning_rate: 2e-3, ..cfg() };
    let r = read(&saved, &other, 0, Some(Resume { state, model: working, extra: None }), None, None);
    assert!(r.err().unwrap().contains("other settings"));
}
