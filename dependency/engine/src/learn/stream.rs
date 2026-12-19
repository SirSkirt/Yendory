//! Streamed reading: a corpus read while it downloads, chunk by chunk, so the whole dataset never
//! has to be on the device first.
//!
//! * **Chunks.** A [`ChunkSource`] gives a stream's documents in numbered chunks (Studio: rows of
//!   a dataset's Parquet files, downloaded ahead and kept in a size-limited cache). The same
//!   number always gives the same documents, so a stopped or crashed reading continues where it
//!   was.
//! * **Ahead of training.** Each stream is read on its own thread, one group of chunks ahead:
//!   while Nova trains on one group the next is fetched and encoded. When it is not ready the
//!   reading waits and says so ([`PretrainEvent::Waiting`]).
//! * **Mixed.** The chunks of a group (`PretrainConfig::pool_chunks`) are cut into training
//!   windows and shuffled together, so a stream sorted by topic is not read in that order.
//! * **Held out and new words from the first chunk.** About one document in ten is held out by a
//!   stable hash of its text (the rule stored corpora use), in every chunk: held-out documents
//!   are never trained on. The first chunk's held-out documents are the checks; its training
//!   documents choose the run's new words, which then stay fixed for the run.
//! * **How long.** `PretrainConfig::tokens` (a stream that ends before is read again from its
//!   start), or `one_pass`: every document once, to the stream's end (the length is estimated
//!   from the stream's size for the learning-rate schedule and the progress).
//!
//! Everything after the data (checks, accepted checkpoints, recovery snapshots) is the reading
//! loop stored corpora use (`corpus.rs`).
use super::corpus::{
    check_resume, check_settings, eval_rows, grow_words, normalize_ascii, read_loop, sample_prompt,
    window_row, Category, Feed, PartHead, PartInfo, Prepared, PretrainConfig, PretrainEvent, PretrainResult,
    ReadingState, StreamPosition, MIN_DOCUMENT_CHARS,
};
use super::lessons::is_held_out;
use super::recovery::{Fingerprint, Recovery};
use super::{Rng, Row};
use crate::model::Bicameral;
use crate::tokenizer::{TokenId, Tokenizer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::time::Duration;

/// A stream's documents, chunk by chunk.
pub trait ChunkSource: Send {
    /// What the stream is (dataset, configuration, split, revision): a reading resumes only on
    /// the same stream.
    fn id(&self) -> String;
    /// The documents of chunk `index` (from 0), as text; `None` after the last chunk. Called on
    /// a background thread, ahead of training; it may wait for a download, and should give up
    /// soon after `stop` is set. The same index must always give the same documents.
    fn chunk(&mut self, index: u64, stop: &AtomicBool) -> Result<Option<Vec<String>>, String>;
    /// The stream's text in bytes, if known (estimated): needed to read it once to its end.
    fn total_bytes(&self) -> Option<u64> {
        None
    }
}

/// One streamed corpus of a reading.
pub struct StreamPart {
    pub name: String,
    pub category: Category,
    pub share: f32,
    pub stage: Option<crate::learn::session::EducationStage>,
    pub source: Box<dyn ChunkSource>,
}

/// A chunk's documents as they are read: plain ASCII, without the end-of-text marks a document
/// cannot contain, long enough to be a document.
fn clean(docs: Vec<String>) -> Vec<String> {
    docs.into_iter()
        .filter_map(|d| {
            let (ascii, _) = normalize_ascii(&d);
            let doc = ascii.replace(super::corpus::END_OF_TEXT, "").trim().to_string();
            (doc.len() >= MIN_DOCUMENT_CHARS).then_some(doc)
        })
        .collect()
}

fn encode(tok: &Tokenizer, docs: &[String]) -> Result<Vec<TokenId>, String> {
    let mut out = Vec::new();
    for d in docs {
        out.extend(tok.encode(d)?);
        out.extend([b'\n' as TokenId, b'\n' as TokenId]);
    }
    Ok(out)
}

/// The seed a group's windows are shuffled with (the same group always in the same order).
fn group_seed(seed: u64, part: usize, group: u64, pass: u32) -> u64 {
    let mut f = Fingerprint::new();
    f.bytes(&seed.to_le_bytes());
    f.bytes(&(part as u64).to_le_bytes());
    f.bytes(&group.to_le_bytes());
    f.bytes(&pass.to_le_bytes());
    f.value()
}

/// A group of chunks, encoded and cut into shuffled training windows.
struct Group {
    index: u64,
    pass: u32,
    stream: Vec<TokenId>,
    starts: Vec<usize>,
}

enum Fetched {
    Group(Group),
    End,
}

/// What a stream's reading thread needs.
struct Ahead {
    part: usize,
    first: Vec<String>,
    tokenizer: Tokenizer,
    window: usize,
    pool: u64,
    seed: u64,
    wrap: bool,
    from: StreamPosition,
}

/// Reads a stream group by group, ahead of training, until the run ends (`halt`) or the stream
/// does (one pass).
fn read_ahead(
    mut source: Box<dyn ChunkSource>,
    a: Ahead,
    tx: SyncSender<Result<Fetched, String>>,
    halt: &AtomicBool,
) {
    let (mut group, mut pass) = (a.from.group, a.from.pass);
    let mut empty_pass = true;
    loop {
        if halt.load(Ordering::Acquire) {
            return;
        }
        let mut docs = Vec::new();
        let mut ended = false;
        for c in group * a.pool..(group + 1) * a.pool {
            let chunk = if c == 0 {
                Some(a.first.clone())
            } else {
                match source.chunk(c, halt) {
                    Ok(chunk) => chunk.map(|d| clean(d).into_iter().filter(|d| !is_held_out(d)).collect()),
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            };
            match chunk {
                Some(d) => docs.extend(d),
                None => {
                    ended = true;
                    break;
                }
            }
            if halt.load(Ordering::Acquire) {
                return;
            }
        }
        if !docs.is_empty() {
            let stream = match encode(&a.tokenizer, &docs) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let mut starts: Vec<usize> =
                (0..stream.len().saturating_sub(1) / a.window).map(|i| i * a.window).collect();
            let mut rng = Rng::new(group_seed(a.seed, a.part, group, pass));
            for i in (1..starts.len()).rev() {
                starts.swap(i, rng.below(i + 1));
            }
            empty_pass &= starts.is_empty();
            if tx.send(Ok(Fetched::Group(Group { index: group, pass, stream, starts }))).is_err() {
                return;
            }
        }
        if ended {
            if !a.wrap {
                let _ = tx.send(Ok(Fetched::End));
                return;
            }
            if empty_pass {
                let _ = tx.send(Err("The stream has no text to train on".into()));
                return;
            }
            // Read again from the start (the tokens asked for are more than the stream has).
            (group, pass, empty_pass) = (0, pass + 1, true);
        } else {
            group += 1;
        }
    }
}

/// One stream as the reading takes its windows.
struct PartStream {
    rx: Receiver<Result<Fetched, String>>,
    group: Option<Group>,
    next: usize,
    /// Windows of the first group to skip (a resumed reading has trained on them).
    skip: u64,
    position: StreamPosition,
}

struct Streams {
    parts: Vec<PartStream>,
    names: Vec<String>,
}

impl Feed for Streams {
    fn rows(
        &mut self,
        k: usize,
        n: usize,
        window: usize,
        _rng: &mut Rng,
        stop: &AtomicBool,
        wait: &mut dyn FnMut(usize),
    ) -> Result<Vec<Row>, String> {
        let name = &self.names[k];
        let p = &mut self.parts[k];
        let mut out = Vec::new();
        while out.len() < n && !p.position.ended {
            let exhausted = p.group.as_ref().map_or(true, |g| p.next >= g.starts.len());
            if exhausted {
                let lost = || format!("{name}: the stream stopped");
                let fetched = match p.rx.try_recv() {
                    Ok(f) => f,
                    Err(TryRecvError::Disconnected) => return Err(lost()),
                    Err(TryRecvError::Empty) => {
                        wait(k);
                        loop {
                            if stop.load(Ordering::Acquire) {
                                return Ok(out);
                            }
                            match p.rx.recv_timeout(Duration::from_millis(200)) {
                                Ok(f) => break f,
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => return Err(lost()),
                            }
                        }
                    }
                };
                match fetched.map_err(|e| format!("{name}: {e}"))? {
                    Fetched::Group(g) => {
                        p.next = (p.skip as usize).min(g.starts.len());
                        p.skip = 0;
                        p.position = StreamPosition {
                            group: g.index,
                            pass: g.pass,
                            taken: p.next as u64,
                            ended: false,
                        };
                        p.group = Some(g);
                    }
                    Fetched::End => {
                        p.group = None;
                        p.position.ended = true;
                    }
                }
                continue;
            }
            let g = p.group.as_ref().expect("a group is being read");
            out.push(window_row(&g.stream, g.starts[p.next], window));
            p.next += 1;
            p.position.taken = p.next as u64;
        }
        Ok(out)
    }

    fn ended(&self, k: usize) -> bool {
        self.parts[k].position.ended
    }

    fn positions(&self) -> Vec<StreamPosition> {
        self.parts.iter().map(|p| p.position.clone()).collect()
    }
}

/// Fingerprint of a streamed reading's corpora (to resume only on the same streams).
fn streams_fingerprint(parts: &[StreamPart]) -> u64 {
    let mut f = Fingerprint::new();
    for p in parts {
        f.text(&p.name);
        f.text(&format!("{:?} {} {:?}", p.category, p.share.to_bits(), p.stage));
        f.text(&p.source.id());
    }
    f.value()
}

/// [`super::corpus::pretrain_mix_with`] for streamed corpora: reads `parts` while they
/// download (module docs), with the same checks, accepted checkpoints and recovery snapshots.
pub fn pretrain_stream_with(
    model: &Bicameral,
    parts: Vec<StreamPart>,
    cfg: &PretrainConfig,
    observer: &mut dyn FnMut(&PretrainEvent),
    on_accepted: &mut dyn FnMut(&Bicameral) -> Result<(), String>,
    stop: &AtomicBool,
    recovery: &mut Recovery<'_, ReadingState>,
) -> Result<PretrainResult, String> {
    if parts.is_empty() {
        return Err("Choose at least one dataset to read".into());
    }
    if let Some(p) = parts.iter().find(|p| !(p.share.is_finite() && p.share > 0.)) {
        return Err(format!("{}: give it a share above 0", p.name));
    }
    check_settings(cfg)?;
    let resume = recovery.resume.take();
    let data = streams_fingerprint(&parts);
    check_resume(model, cfg, data, parts.len(), resume.as_ref())?;
    if resume.as_ref().is_some_and(|r| r.state.stream.len() != parts.len()) {
        return Err("This recovery snapshot does not match the streams; start a new reading".into());
    }
    let mut parts = parts;
    // The first chunk of every stream: its held-out documents are the checks, its training
    // documents choose the new words.
    let mut firsts = Vec::new();
    let mut held_outs = Vec::new();
    for p in &mut parts {
        let docs =
            clean(p.source.chunk(0, stop)?.ok_or_else(|| format!("{}: the stream has no data", p.name))?);
        let (held, train): (Vec<String>, Vec<String>) = docs.into_iter().partition(|d| is_held_out(d));
        if held.is_empty() || train.is_empty() {
            return Err(format!(
                "{}: its first chunk is too small (it needs documents to train on and about one in ten held out)",
                p.name
            ));
        }
        firsts.push(train);
        held_outs.push(held);
    }
    let mut current = match &resume {
        Some(r) => r.model.clone(),
        None => model.clone(),
    };
    let mut new_words = resume.as_ref().map_or(0, |r| r.state.new_words);
    if cfg.grow_vocabulary && resume.is_none() {
        new_words = grow_words(&mut current, cfg, firsts.iter().flatten().map(String::as_str))?;
    }
    let window = cfg.window.min(current.config.max_tokens);
    let per_part_windows = (cfg.eval_windows / parts.len()).max(24);
    let mut probes = Vec::new();
    let mut prompts = Vec::new();
    let mut infos = Vec::new();
    let mut estimate = 0u64;
    for ((p, train), held) in parts.iter().zip(&firsts).zip(&held_outs) {
        let held_tokens = encode(&current.tokenizer, held)?;
        let train_tokens = encode(&current.tokenizer, train)?;
        if train_tokens.len() < window + 1 {
            return Err(format!("{}: its first chunk is too small for one training window", p.name));
        }
        probes.push(eval_rows(&held_tokens, window, per_part_windows));
        prompts.push(sample_prompt(held));
        if cfg.one_pass {
            let bytes = p.source.total_bytes().ok_or_else(|| {
                format!("{}: its size is not known, so it cannot be read once to its end; read a number of tokens", p.name)
            })?;
            // Tokens per byte measured on the first chunk; the held-out tenth is not trained on.
            let train_bytes: usize = train.iter().map(|d| d.len() + 2).sum();
            estimate += (bytes as f64 * 0.9 * train_tokens.len() as f64 / train_bytes.max(1) as f64) as u64;
        }
        infos.push(PartInfo {
            name: p.name.clone(),
            category: p.category,
            share: p.share,
            stage: p.stage,
            train_documents: train.len(),
            held_out_documents: held.len(),
            train_tokens: train_tokens.len(),
            held_out_tokens: held_tokens.len(),
        });
    }
    let tokens = if cfg.one_pass { estimate.max(1) } else { cfg.tokens };
    let steps = tokens.div_ceil((cfg.batch_size * window) as u64).max(1);
    let heads: Vec<PartHead> = parts
        .iter()
        .map(|p| PartHead { name: p.name.clone(), category: p.category, share: p.share, stage: p.stage })
        .collect();
    let names: Vec<String> = heads.iter().map(|h| h.name.clone()).collect();
    let starts = resume
        .as_ref()
        .map_or_else(|| vec![StreamPosition::default(); parts.len()], |r| r.state.stream.clone());
    let tokenizer = current.tokenizer.clone();
    let prepared =
        Prepared { current, new_words, window, probes, prompts, infos, steps, one_pass: cfg.one_pass };
    let halt = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut streams = Vec::new();
        for (k, ((p, first), from)) in parts.into_iter().zip(firsts).zip(starts).enumerate() {
            let (tx, rx) = sync_channel(1);
            let ahead = Ahead {
                part: k,
                first,
                tokenizer: tokenizer.clone(),
                window,
                pool: cfg.pool_chunks.max(1) as u64,
                seed: cfg.seed,
                wrap: !cfg.one_pass,
                from: StreamPosition { taken: 0, ended: false, ..from.clone() },
            };
            let source = p.source;
            let halt = &halt;
            scope.spawn(move || read_ahead(source, ahead, tx, halt));
            // An ended stream stays ended (it is not read again).
            let position = from.clone();
            streams.push(PartStream { rx, group: None, next: 0, skip: from.taken, position });
        }
        let mut feed = Streams { parts: streams, names };
        let r = read_loop(
            model,
            &heads,
            cfg,
            prepared,
            &mut feed,
            data,
            resume,
            observer,
            on_accepted,
            stop,
            recovery,
        );
        halt.store(true, Ordering::Release);
        drop(feed);
        r
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Chunks(Vec<Vec<String>>);
    impl ChunkSource for Chunks {
        fn id(&self) -> String {
            "test".into()
        }
        fn chunk(&mut self, index: u64, _stop: &AtomicBool) -> Result<Option<Vec<String>>, String> {
            Ok(self.0.get(index as usize).cloned())
        }
    }

    #[test]
    fn a_group_is_cut_into_every_window_once_in_a_stable_order() {
        let docs: Vec<String> =
            (0..40).map(|i| format!("Document number {i} tells a short story.")).collect();
        let mut tok = Tokenizer::new();
        tok.set_words(vec![]);
        let run = |pass| {
            let (tx, rx) = sync_channel(4);
            let halt = AtomicBool::new(false);
            let first = clean(docs[..20].to_vec()).into_iter().filter(|d| !is_held_out(d)).collect();
            let ahead = Ahead {
                part: 0,
                first,
                tokenizer: tok.clone(),
                window: 8,
                pool: 2,
                seed: 3,
                wrap: false,
                from: StreamPosition { group: 0, pass, taken: 0, ended: false },
            };
            read_ahead(Box::new(Chunks(vec![docs[..20].to_vec(), docs[20..].to_vec()])), ahead, tx, &halt);
            rx.into_iter().collect::<Vec<_>>()
        };
        let a = run(0);
        let b = run(0);
        let (Ok(Fetched::Group(ga)), Ok(Fetched::Group(gb))) = (&a[0], &b[0]) else { panic!("a group") };
        assert_eq!(ga.starts, gb.starts, "the same group is shuffled the same way");
        let mut sorted = ga.starts.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..ga.starts.len()).map(|i| i * 8).collect::<Vec<_>>(), "every window once");
        assert!(matches!(a.last(), Some(Ok(Fetched::End))));
        let Ok(Fetched::Group(gc)) = &run(1)[0] else { panic!("a group") };
        assert_ne!(ga.starts, gc.starts, "another pass, another order");
    }
}
