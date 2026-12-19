//! Corpus pre-training ("reading"): plain next-token training on a text corpus before the
//! teacher lessons. The model reads ordinary text (for example short stories) so it starts the
//! lessons already knowing how English words and sentences go together.
//!
//! The same rules as lessons apply: about 10% of documents are held out by a stable hash of their
//! text and never trained on, word units are learned from the training documents only, and the
//! trainer decides what is kept: a checkpoint is accepted only when it lowers the held-out loss,
//! and the model returned is the best accepted checkpoint (the input model unchanged when no
//! checkpoint ever improved on it).
use super::lessons::{grow_vocabulary_from_texts, is_held_out};
use super::recovery::{same_shape, Fingerprint, Recovery, Resume, Snapshot, Timer};
use super::{lr_schedule, Rng, Row};
use crate::model::{Ablation, Bicameral, Focus};
use crate::tokenizer::TokenId;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

/// Separator between stories in the TinyStories files.
pub const END_OF_TEXT: &str = "<|endoftext|>";
/// Documents shorter than this (in characters, after normalisation) are skipped.
pub const MIN_DOCUMENT_CHARS: usize = 16;

/// Converts text to the ASCII the tokenizer reads: typographic quotes, dashes, ellipses and
/// spaces become their ASCII forms, common accented Latin letters lose their accents, and
/// anything else is dropped. Line endings become `\n`. Returns the text and the number of
/// characters dropped.
pub fn normalize_ascii(text: &str) -> (String, usize) {
    let mut out = String::with_capacity(text.len());
    let mut dropped = 0;
    for c in text.chars() {
        match c {
            '\n' => out.push('\n'),
            '\r' => {}
            '\t' => out.push(' '),
            ' '..='~' => out.push(c),
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{00B4}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' | '\u{00AB}' | '\u{00BB}' => {
                out.push('"')
            }
            '\u{2010}'..='\u{2015}' | '\u{2212}' => out.push('-'),
            '\u{2026}' => out.push_str("..."),
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => out.push(' '),
            '\u{200B}'..='\u{200D}' | '\u{FEFF}' => {}
            _ => match fold_latin(c) {
                Some(s) => out.push_str(s),
                None => dropped += 1,
            },
        }
    }
    (out, dropped)
}

fn fold_latin(c: char) -> Option<&'static str> {
    Some(match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => "a",
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => "A",
        'è' | 'é' | 'ê' | 'ë' => "e",
        'È' | 'É' | 'Ê' | 'Ë' => "E",
        'ì' | 'í' | 'î' | 'ï' => "i",
        'Ì' | 'Í' | 'Î' | 'Ï' => "I",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => "o",
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => "O",
        'ù' | 'ú' | 'û' | 'ü' => "u",
        'Ù' | 'Ú' | 'Û' | 'Ü' => "U",
        'ý' | 'ÿ' => "y",
        'Ý' => "Y",
        'ñ' => "n",
        'Ñ' => "N",
        'ç' => "c",
        'Ç' => "C",
        'ß' => "ss",
        'æ' => "ae",
        'Æ' => "AE",
        'œ' => "oe",
        'Œ' => "OE",
        _ => return None,
    })
}

/// Splits normalised text into documents: at `<|endoftext|>` when the corpus uses it
/// (TinyStories), otherwise at blank lines (paragraphs). Lines are trimmed, runs of blank lines
/// inside a document are collapsed, and very short documents are skipped.
pub fn split_documents(text: &str) -> Vec<String> {
    let parts: Vec<&str> = if text.contains(END_OF_TEXT) {
        text.split(END_OF_TEXT).collect()
    } else {
        text.split("\n\n").collect()
    };
    parts
        .into_iter()
        .filter_map(|p| {
            let lines: Vec<&str> = p.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
            let doc = lines.join("\n");
            (doc.len() >= MIN_DOCUMENT_CHARS).then_some(doc)
        })
        .collect()
}

/// A corpus ready for training: documents split into training and held-out sets.
#[derive(Clone, Debug)]
pub struct Corpus {
    pub train: Vec<String>,
    pub held_out: Vec<String>,
    /// Characters that could not be represented in ASCII and were dropped.
    pub dropped_chars: usize,
}

impl Corpus {
    /// Normalises `text`, splits it into documents and holds out about 10% of them by a stable
    /// hash of their text (the same rule as lesson units).
    pub fn prepare(text: &str) -> Corpus {
        let (ascii, dropped_chars) = normalize_ascii(text);
        let (mut train, mut held_out) = (Vec::new(), Vec::new());
        for doc in split_documents(&ascii) {
            if is_held_out(&doc) {
                held_out.push(doc);
            } else {
                train.push(doc);
            }
        }
        Corpus { train, held_out, dropped_chars }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PretrainConfig {
    /// How many tokens to read (target tokens trained on); the run may stop earlier.
    pub tokens: u64,
    pub batch_size: usize,
    /// Tokens per training window (at most the model's context length).
    pub window: usize,
    pub learning_rate: f32,
    /// Evaluate the held-out loss this many times over the run (at least).
    pub evaluations: usize,
    /// Held-out windows scored at each evaluation (shared between the corpora of a mix, at
    /// least 24 each, fewer only when a corpus's held-out text is shorter).
    pub eval_windows: usize,
    /// A checkpoint is accepted only if it lowers the best held-out loss by at least this much.
    pub min_loss_improvement: f32,
    /// Stop after this many evaluations in a row without an accepted checkpoint.
    pub patience: usize,
    /// Learn word units from the corpus, up to `max_words` in total across all sessions
    /// (leave room for lessons); never more than the model's vocabulary holds.
    pub grow_vocabulary: bool,
    pub max_words: usize,
    /// Vocabulary limit (learned word units). `None`: the model's allocated slots. A larger
    /// limit adds slots as words are learned (`max_words` still caps what reading adds).
    pub word_limit: Option<usize>,
    /// Experimental bicameral education: Dense + interconnect only (A), the transformer only
    /// (B), or the whole brain with Dense's contribution protected (C). `None`: whole brain.
    pub education: Option<crate::learn::session::EducationStage>,
    /// With `education`, a checkpoint is not accepted if Dense's contribution falls below this
    /// share of the best checkpoint's.
    pub keep_dense_reliance: f32,
    pub min_word_count: usize,
    pub seed: u64,
    /// Streamed corpora (`stream.rs`): read each once, to its end, instead of reading `tokens`
    /// (which then repeats a stream from its start when it ends).
    pub one_pass: bool,
    /// Streamed corpora: chunks shuffled together into one group of training windows.
    pub pool_chunks: usize,
}

impl Default for PretrainConfig {
    fn default() -> Self {
        Self {
            tokens: 2_000_000,
            batch_size: 16,
            window: 128,
            learning_rate: 1e-3,
            evaluations: 20,
            eval_windows: 192,
            min_loss_improvement: 0.002,
            patience: 6,
            grow_vocabulary: true,
            max_words: 192,
            word_limit: None,
            education: None,
            keep_dense_reliance: 0.5,
            min_word_count: 12,
            seed: 1,
            one_pass: false,
            pool_chunks: 4,
        }
    }
}

/// What kind of text a corpus is, for mixing and for bicameral reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Stories and other ordinary prose.
    #[default]
    General,
    /// Facts about the world (encyclopedia text, explanations).
    Knowledge,
    /// Dialogue, in `U:` / `N:` turns.
    Conversation,
    /// Problems with worked answers.
    Reasoning,
}

/// One corpus of a reading mix.
#[derive(Clone, Debug)]
pub struct MixPart {
    pub name: String,
    pub category: Category,
    pub corpus: Corpus,
    /// Relative share of training batches.
    pub share: f32,
    /// Bicameral reading: the education stage this corpus is read in (None: whole brain).
    pub stage: Option<crate::learn::session::EducationStage>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartInfo {
    pub name: String,
    pub category: Category,
    /// Share of training batches (the shares add up to 1).
    pub share: f32,
    pub stage: Option<crate::learn::session::EducationStage>,
    pub train_documents: usize,
    pub held_out_documents: usize,
    pub train_tokens: usize,
    pub held_out_tokens: usize,
}

/// One corpus's held-out check within an evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartEvaluation {
    pub name: String,
    pub category: Category,
    pub held_out_loss: f32,
    pub dense_reliance: f32,
    pub sample_prompt: String,
    pub sample: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PretrainEvent {
    Started {
        train_documents: usize,
        held_out_documents: usize,
        train_tokens: usize,
        held_out_tokens: usize,
        new_words: usize,
        steps: u64,
        baseline_loss: f32,
        /// Held-out loss rise when Dense's input to the transformer is cut, before reading.
        #[serde(default)]
        baseline_dense_reliance: f32,
        /// The corpora read (one for a single corpus).
        #[serde(default)]
        parts: Vec<PartInfo>,
        /// The run continues from a recovery snapshot taken after this many steps.
        #[serde(default)]
        resumed_from: Option<u64>,
    },
    Batch {
        step: u64,
        steps: u64,
        tokens: u64,
        loss: f32,
        learning_rate: f32,
        /// Index of the corpus this batch came from.
        #[serde(default)]
        part: usize,
    },
    Evaluated(Evaluation),
    /// A streamed corpus's next chunk is not ready: reading waits for it (`part`: its index).
    Waiting {
        part: usize,
    },
    Finished {
        accepted: bool,
        best_loss: f32,
        tokens: u64,
        stopped: bool,
        early_stop: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub step: u64,
    pub tokens: u64,
    /// Mean training loss since the previous evaluation.
    pub train_loss: f32,
    pub held_out_loss: f32,
    pub best_loss: f32,
    pub accepted: bool,
    /// Dense's measured contribution: how much the held-out loss rises when Dense's input to
    /// the transformer is cut.
    #[serde(default)]
    pub dense_reliance: f32,
    /// Greedy continuation of the start of a held-out document, written by the model.
    pub sample_prompt: String,
    pub sample: String,
    /// Each corpus's held-out loss, Dense reliance and sample (several when reading a mix).
    #[serde(default)]
    pub parts: Vec<PartEvaluation>,
    /// Why the checkpoint was not accepted (None when accepted).
    #[serde(default)]
    pub reason: Option<String>,
}

/// Dense's contribution is protected only once it is clearly above measurement noise: an
/// untrained model's Dense reliance is a few hundredths of a nat and moves at random.
pub const GUARDED_RELIANCE: f32 = 0.05;

pub struct PretrainResult {
    /// The best accepted checkpoint; the input model unchanged when none was accepted.
    pub model: Bicameral,
    pub accepted: bool,
    pub baseline_loss: f32,
    pub best_loss: f32,
    /// Target tokens trained on (including any after the best checkpoint).
    pub tokens: u64,
    pub new_words: usize,
    pub evaluations: Vec<Evaluation>,
    pub stopped: bool,
    pub early_stop: bool,
}

/// Where a reading was when a recovery snapshot was taken (with its working model): enough to
/// continue it from the same batch, with the same random draws and the same judge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReadingState {
    /// The reading's settings; a run resumes only with the same.
    pub cfg: PretrainConfig,
    /// Fingerprint of the corpora read (names, shares, stages and every document).
    pub data: u64,
    /// Steps done, and the run's steps.
    pub step: u64,
    pub steps: u64,
    pub tokens: u64,
    /// The random generator's state.
    pub rng: u64,
    /// Interleaving: how far each corpus is behind its share.
    pub owed: Vec<f32>,
    pub new_words: usize,
    /// The model's optimizer step when the run started, and the accepted checkpoint's (if one
    /// was accepted): a resumed run checks that it is given that model.
    pub start_step: u64,
    pub accepted_step: Option<u64>,
    pub baseline_loss: f32,
    pub baseline_dense_reliance: f32,
    pub best_loss: f32,
    pub best_reliance: f32,
    pub misses: usize,
    /// Training loss since the last check (sum and count).
    pub since_eval: f64,
    pub since_n: usize,
    /// A check fell due and had not run yet.
    pub due: bool,
    pub evaluations: Vec<Evaluation>,
    /// Where each streamed corpus was (empty when the corpora are stored).
    #[serde(default)]
    pub stream: Vec<StreamPosition>,
}

/// The judge's record during a reading.
struct ReadingJudge {
    best: Option<Bicameral>,
    best_loss: f32,
    best_reliance: f32,
    misses: usize,
    evaluations: Vec<Evaluation>,
}

/// Fingerprint of a reading's corpora (to resume only on the same data).
fn parts_fingerprint(parts: &[MixPart]) -> u64 {
    let mut f = Fingerprint::new();
    for p in parts {
        f.text(&p.name);
        f.text(&format!("{:?} {} {:?}", p.category, p.share.to_bits(), p.stage));
        for d in p.corpus.train.iter().chain(&p.corpus.held_out) {
            f.text(d);
        }
        f.text("");
    }
    f.value()
}

/// Encodes documents into one token stream, each document followed by a blank line.
fn encode_stream(model: &Bicameral, docs: &[String]) -> Result<Vec<TokenId>, String> {
    let threads = super::cpu_threads().max(1);
    let chunk = docs.len().div_ceil(threads).max(1);
    let parts: Vec<Result<Vec<TokenId>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = docs
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for d in part {
                        out.extend(model.tokenizer.encode(d)?);
                        out.extend([b'\n' as TokenId, b'\n' as TokenId]);
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("Encoding thread failed".into())))
            .collect()
    });
    let mut stream = Vec::new();
    for p in parts {
        stream.extend(p?);
    }
    Ok(stream)
}

pub(crate) fn window_row(stream: &[TokenId], start: usize, len: usize) -> Row {
    let w = &stream[start..start + len + 1];
    Row { ids: w[..len].to_vec(), targets: w[1..].to_vec(), mask: vec![1.; len] }
}

/// Fixed, evenly spaced held-out windows (the same ones at every evaluation).
pub(crate) fn eval_rows(stream: &[TokenId], window: usize, count: usize) -> Vec<Row> {
    if stream.len() < 2 {
        return Vec::new();
    }
    let len = window.min(stream.len() - 1);
    let room = stream.len() - len - 1;
    let n = count.min(room / len.max(1) + 1).max(1);
    (0..n).map(|i| window_row(stream, if n == 1 { 0 } else { i * room / (n - 1) }, len)).collect()
}

fn mean_loss(model: &Bicameral, rows: &[Row]) -> Result<f32, String> {
    mean_loss_with(model, rows, Ablation::default())
}

/// How much the held-out loss rises when Dense's input to the transformer is cut.
fn dense_reliance(model: &Bicameral, rows: &[Row], loss: f32) -> Result<f32, String> {
    Ok(mean_loss_with(model, rows, Ablation { no_afferent: true, ..Ablation::default() })? - loss)
}

fn mean_loss_with(model: &Bicameral, rows: &[Row], abl: Ablation) -> Result<f32, String> {
    // Forward passes only (held-out windows have every target weighted 1).
    super::batch_loss(model, rows, abl)
}

/// The start of a held-out document, used as the sample prompt: up to the model's first turn
/// in a conversation (`... N: `), otherwise its first words.
pub(crate) fn sample_prompt(held_out: &[String]) -> String {
    let doc = held_out.first().map(String::as_str).unwrap_or("Once upon a time");
    if let Some(i) = doc.find("\nN: ").filter(|&i| i < 600) {
        return doc[..i + 4].to_string();
    }
    let line = doc.lines().next().unwrap_or(doc);
    let words: Vec<&str> = line.split(' ').take(6).collect();
    words.join(" ")
}

/// Tokens the model writes for a reading sample, at most.
const SAMPLE_TOKENS: usize = 120;

/// The model's own continuation of a sample prompt (greedy, nothing filtered), up to
/// `SAMPLE_TOKENS` tokens. Line breaks before any text are skipped rather than ending the
/// sample. A conversation reply (prompt ending in `N: `) ends at its line break; other text ends
/// at a blank line or at the end of a document.
fn sample(model: &Bicameral, prompt: &str) -> String {
    let run = || -> Result<String, String> {
        let ids = model.tokenizer.encode(prompt)?;
        let mut cache = crate::KvCache::new(model, Ablation::default());
        let mut probs = Vec::new();
        for &id in &ids {
            probs = model.predict_cached(&mut cache, id)?;
        }
        let conversation = prompt.ends_with("N: ");
        let mut out = Vec::new();
        let mut text = String::new();
        for _ in 0..SAMPLE_TOKENS {
            let Some(next) = probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0) else {
                break;
            };
            out.push(next as crate::TokenId);
            text = model.tokenizer.decode(&out)?.trim_start_matches('\n').to_string();
            let end = if conversation { text.find('\n') } else { text.find("\n\n") };
            let end = match (end, text.find("<|endoftext|>")) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            if let Some(i) = end {
                text.truncate(i);
                break;
            }
            probs = model.predict_cached(&mut cache, next as crate::TokenId)?;
        }
        Ok(text.trim_end().to_string())
    };
    run().unwrap_or_default()
}

/// Reads one corpus: trains on random windows of the training documents (the whole model, or
/// the parts `cfg.education` chooses), evaluates the held-out loss at regular intervals and
/// keeps the best checkpoint. `on_accepted` is called with every newly accepted checkpoint (to
/// save progress); `stop` ends the run at the next batch and the best accepted checkpoint is
/// returned.
pub fn pretrain(
    model: &Bicameral,
    corpus: &Corpus,
    cfg: &PretrainConfig,
    observer: &mut dyn FnMut(&PretrainEvent),
    on_accepted: &mut dyn FnMut(&Bicameral) -> Result<(), String>,
    stop: &AtomicBool,
) -> Result<PretrainResult, String> {
    let part = MixPart {
        name: "corpus".into(),
        category: Category::General,
        corpus: corpus.clone(),
        share: 1.,
        stage: cfg.education,
    };
    pretrain_mix(model, &[part], cfg, observer, on_accepted, stop)
}

fn focus_of(stage: Option<crate::learn::session::EducationStage>) -> Focus {
    use crate::learn::session::EducationStage;
    match stage {
        None | Some(EducationStage::Cooperative) => Focus::Joint,
        Some(EducationStage::DenseKnowledge) => Focus::DenseAndInterconnect,
        Some(EducationStage::TransformerLanguage) => Focus::Left,
    }
}

/// A checkpoint and its held-out check: overall loss, overall Dense reliance and per-corpus
/// values, with a sample per corpus.
struct Measured {
    model: Bicameral,
    step: u64,
    tokens: u64,
    train_loss: f32,
    check: (f32, f32, Vec<(f32, f32)>),
    samples: Vec<String>,
}

/// Reads several corpora interleaved, each batch from one corpus in proportion to the shares
/// (so earlier corpora are not forgotten while later ones are read). Each corpus is read in its
/// own stage (`MixPart::stage`, bicameral reading) or by the whole brain. The held-out loss is
/// checked per corpus; a checkpoint is accepted when the share-weighted held-out loss improves
/// (and, in bicameral reading, Dense's contribution is kept). `cfg.education` is not used here.
pub fn pretrain_mix(
    model: &Bicameral,
    parts: &[MixPart],
    cfg: &PretrainConfig,
    observer: &mut dyn FnMut(&PretrainEvent),
    on_accepted: &mut dyn FnMut(&Bicameral) -> Result<(), String>,
    stop: &AtomicBool,
) -> Result<PretrainResult, String> {
    pretrain_mix_with(model, parts, cfg, observer, on_accepted, stop, &mut Recovery::none())
}

/// [`pretrain_mix`] with recovery snapshots (`recovery.every`, and when stopped) and, with
/// `recovery.resume`, continuing a run from its snapshot. `model` is then the model as it is
/// saved now: the run's accepted checkpoint, or the model it started from when none was
/// accepted. A snapshot of other settings or other corpora is refused.
pub fn pretrain_mix_with(
    model: &Bicameral,
    parts: &[MixPart],
    cfg: &PretrainConfig,
    observer: &mut dyn FnMut(&PretrainEvent),
    on_accepted: &mut dyn FnMut(&Bicameral) -> Result<(), String>,
    stop: &AtomicBool,
    recovery: &mut Recovery<'_, ReadingState>,
) -> Result<PretrainResult, String> {
    if parts.is_empty() {
        return Err("Choose at least one corpus to read".into());
    }
    for p in parts {
        if p.corpus.train.is_empty() || p.corpus.held_out.is_empty() {
            return Err(format!(
                "{} is too small: it needs training documents and held-out documents \
                 (about one document in ten is held out)",
                p.name
            ));
        }
        if !(p.share.is_finite() && p.share > 0.) {
            return Err(format!("{}: give it a share above 0", p.name));
        }
    }
    check_settings(cfg)?;
    let heads: Vec<PartHead> = parts
        .iter()
        .map(|p| PartHead { name: p.name.clone(), category: p.category, share: p.share, stage: p.stage })
        .collect();
    let resume = recovery.resume.take();
    let data = if recovery.wanted() || resume.is_some() { parts_fingerprint(parts) } else { 0 };
    check_resume(model, cfg, data, parts.len(), resume.as_ref())?;
    let mut current = match &resume {
        Some(r) => r.model.clone(),
        None => model.clone(),
    };
    let mut new_words = resume.as_ref().map_or(0, |r| r.state.new_words);
    // A resumed run's working model already has the words this run learned.
    if cfg.grow_vocabulary && resume.is_none() {
        new_words = grow_words(
            &mut current,
            cfg,
            parts.iter().flat_map(|p| p.corpus.train.iter().map(String::as_str)),
        )?;
    }
    let window = cfg.window.min(current.config.max_tokens);
    // At least 24 windows per corpus, so one corpus's check is not decided by a few windows.
    let per_part_windows = (cfg.eval_windows / parts.len()).max(24);
    let mut trains = Vec::new();
    let mut probes = Vec::new();
    let mut prompts = Vec::new();
    let mut infos = Vec::new();
    for (p, h) in parts.iter().zip(&heads) {
        let train = encode_stream(&current, &p.corpus.train)?;
        let held = encode_stream(&current, &p.corpus.held_out)?;
        if train.len() < window + 1 {
            return Err(format!("{} is too small for one training window", p.name));
        }
        probes.push(eval_rows(&held, window, per_part_windows));
        prompts.push(sample_prompt(&p.corpus.held_out));
        infos.push(PartInfo {
            name: p.name.clone(),
            category: p.category,
            share: h.share,
            stage: p.stage,
            train_documents: p.corpus.train.len(),
            held_out_documents: p.corpus.held_out.len(),
            train_tokens: train.len(),
            held_out_tokens: held.len(),
        });
        trains.push(train);
    }
    let steps = cfg.tokens.div_ceil((cfg.batch_size * window) as u64).max(1);
    let prepared = Prepared { current, new_words, window, probes, prompts, infos, steps, one_pass: false };
    read_loop(
        model,
        &heads,
        cfg,
        prepared,
        &mut Stored { trains },
        data,
        resume,
        observer,
        on_accepted,
        stop,
        recovery,
    )
}

/// A reading's corpus as the reading loop sees it (its data comes from a [`Feed`]).
pub(crate) struct PartHead {
    pub name: String,
    pub category: Category,
    pub share: f32,
    pub stage: Option<crate::learn::session::EducationStage>,
}

/// A reading ready to run: the working model (with this run's words), the held-out windows
/// and sample prompts of each corpus, and the run's length in steps.
pub(crate) struct Prepared {
    pub current: Bicameral,
    pub new_words: usize,
    pub window: usize,
    pub probes: Vec<Vec<Row>>,
    pub prompts: Vec<String>,
    pub infos: Vec<PartInfo>,
    /// Steps of the run; with `one_pass`, an estimate (the run ends when the data does).
    pub steps: u64,
    pub one_pass: bool,
}

/// Where a reading's training windows come from: stored corpora (random windows) or streams
/// (`stream.rs`).
pub(crate) trait Feed {
    /// Up to `n` training windows of corpus `k`. Fewer, or none, when its data has ended (one
    /// pass) or `stop` was set while waiting for data; `wait(k)` is called when a stream makes
    /// the reading wait.
    fn rows(
        &mut self,
        k: usize,
        n: usize,
        window: usize,
        rng: &mut Rng,
        stop: &AtomicBool,
        wait: &mut dyn FnMut(usize),
    ) -> Result<Vec<Row>, String>;
    /// Corpus `k` has no more data (a stream read once, to its end).
    fn ended(&self, _k: usize) -> bool {
        false
    }
    /// Where each stream is, for a recovery snapshot (empty for stored corpora).
    fn positions(&self) -> Vec<StreamPosition> {
        Vec::new()
    }
}

/// Stored corpora: random windows of each corpus's training text.
struct Stored {
    trains: Vec<Vec<TokenId>>,
}

impl Feed for Stored {
    fn rows(
        &mut self,
        k: usize,
        n: usize,
        window: usize,
        rng: &mut Rng,
        _stop: &AtomicBool,
        _wait: &mut dyn FnMut(usize),
    ) -> Result<Vec<Row>, String> {
        let train = &self.trains[k];
        Ok((0..n).map(|_| window_row(train, rng.below(train.len() - window), window)).collect())
    }
}

/// Where a stream was when a recovery snapshot was taken: the group of chunks being read, the
/// pass, and the windows of that group already trained on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamPosition {
    pub group: u64,
    pub pass: u32,
    pub taken: u64,
    pub ended: bool,
}

pub(crate) fn check_settings(cfg: &PretrainConfig) -> Result<(), String> {
    if cfg.batch_size == 0
        || cfg.window < 2
        || !cfg.learning_rate.is_finite()
        || cfg.learning_rate <= 0.
        || (cfg.tokens == 0 && !cfg.one_pass)
    {
        return Err("Invalid pre-training settings".into());
    }
    Ok(())
}

/// A snapshot fits this reading: the same settings and data, and a working model of the run's
/// shape.
pub(crate) fn check_resume(
    model: &Bicameral,
    cfg: &PretrainConfig,
    data: u64,
    parts: usize,
    resume: Option<&Resume<ReadingState>>,
) -> Result<(), String> {
    let Some(r) = resume else { return Ok(()) };
    let s = &r.state;
    if s.cfg != *cfg {
        return Err("This reading was saved with other settings; start a new reading".into());
    }
    if s.data != data {
        return Err("The corpora changed since this reading was saved; start a new reading".into());
    }
    // The working model has the run's vocabulary; the saved model is the run's accepted
    // checkpoint (same shape) or the model it started from (vocabulary not yet grown).
    let mut a = r.model.config.clone();
    let mut b = model.config.clone();
    (a.vocab, b.vocab) = (0, 0);
    let fits = if s.accepted_step.is_some() { same_shape(&r.model, model) } else { a == b };
    if !fits || s.owed.len() != parts || (!cfg.one_pass && s.step > s.steps) {
        return Err("This recovery snapshot does not match the model; start a new reading".into());
    }
    Ok(())
}

/// Learns the run's word units from `texts` (up to the limits); returns how many are new.
pub(crate) fn grow_words<'a>(
    current: &mut Bicameral,
    cfg: &PretrainConfig,
    texts: impl IntoIterator<Item = &'a str>,
) -> Result<usize, String> {
    let limit = cfg.word_limit.unwrap_or(current.word_capacity());
    let cap = cfg.max_words.min(limit).max(current.tokenizer.words().len());
    let words = grow_vocabulary_from_texts(current.tokenizer.words(), texts, cap, cfg.min_word_count);
    let new_words = words.len() - current.tokenizer.words().len();
    if words.len() > current.word_capacity() {
        *current = current.with_word_capacity(words.len(), cfg.seed ^ 0x5EED)?;
    }
    current.tokenizer.set_words(words);
    Ok(new_words)
}

/// The reading itself, from prepared corpora and a feed of training windows: interleaves the
/// corpora by share, checks the held-out loss, keeps the best checkpoint, takes recovery
/// snapshots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_loop(
    model: &Bicameral,
    parts: &[PartHead],
    cfg: &PretrainConfig,
    prepared: Prepared,
    feed: &mut dyn Feed,
    data: u64,
    resume: Option<Resume<ReadingState>>,
    observer: &mut dyn FnMut(&PretrainEvent),
    on_accepted: &mut dyn FnMut(&Bicameral) -> Result<(), String>,
    stop: &AtomicBool,
    recovery: &mut Recovery<'_, ReadingState>,
) -> Result<PretrainResult, String> {
    let Prepared { mut current, new_words, window, probes, prompts, infos, steps, one_pass } = prepared;
    let total_share: f32 = parts.iter().map(|p| p.share).sum();
    let shares: Vec<f32> = parts.iter().map(|p| p.share / total_share).collect();
    let bicameral = parts.iter().any(|p| p.stage.is_some());
    let start_step = resume.as_ref().map_or(model.step, |r| r.state.start_step);
    let warmup = (steps / 20).clamp(1, 200);
    let eval_every = (steps / cfg.evaluations.max(1) as u64).max(1);
    if resume.as_ref().is_some_and(|r| r.state.steps != steps) {
        return Err("This recovery snapshot does not match the reading's length; start a new reading".into());
    }

    // Held-out loss and Dense reliance of every part; the overall values are share-weighted.
    type Check = (f32, f32, Vec<(f32, f32)>);
    let check = |m: &Bicameral| -> Result<Check, String> {
        let mut per = Vec::new();
        for rows in &probes {
            let l = mean_loss(m, rows)?;
            per.push((l, dense_reliance(m, rows, l)?));
        }
        let loss = per.iter().zip(&shares).map(|((l, _), s)| l * s).sum();
        let rel = per.iter().zip(&shares).map(|((_, r), s)| r * s).sum();
        Ok((loss, rel, per))
    };
    let (baseline_loss, baseline_dense_reliance) = match &resume {
        Some(r) => (r.state.baseline_loss, r.state.baseline_dense_reliance),
        None => {
            let (l, r, _) = check(&current)?;
            (l, r)
        }
    };
    // The judge, as it was when the snapshot was taken. A checkpoint accepted after the
    // snapshot (saved before the run was interrupted) is measured again and kept as the best.
    let mut j = ReadingJudge {
        best: None,
        best_loss: baseline_loss,
        best_reliance: baseline_dense_reliance,
        misses: 0,
        evaluations: Vec::new(),
    };
    let mut accepted_step = None;
    if let Some(r) = &resume {
        let s = &r.state;
        (j.best_loss, j.best_reliance, j.misses) = (s.best_loss, s.best_reliance, s.misses);
        j.evaluations = s.evaluations.clone();
        let expected = s.accepted_step.unwrap_or(s.start_step);
        if model.step == expected {
            if s.accepted_step.is_some() {
                j.best = Some(model.clone());
            }
        } else if model.step > r.model.step && same_shape(&r.model, model) {
            let (l, rel, _) = check(model)?;
            (j.best_loss, j.best_reliance, j.misses) = (l, rel, 0);
            j.best = Some(model.clone());
        } else {
            return Err("The model was changed after this reading was saved; start a new reading".into());
        }
        accepted_step = j.best.as_ref().map(|m| m.step);
    }
    observer(&PretrainEvent::Started {
        train_documents: infos.iter().map(|i| i.train_documents).sum(),
        held_out_documents: infos.iter().map(|i| i.held_out_documents).sum(),
        train_tokens: infos.iter().map(|i| i.train_tokens).sum(),
        held_out_tokens: infos.iter().map(|i| i.held_out_tokens).sum(),
        new_words,
        steps,
        baseline_loss,
        baseline_dense_reliance,
        parts: infos,
        resumed_from: resume.as_ref().map(|r| r.state.step),
    });

    let mut rng = Rng::new(resume.as_ref().map_or(cfg.seed, |r| r.state.rng));
    let (mut since_eval, mut since_n) =
        resume.as_ref().map_or((0., 0), |r| (r.state.since_eval, r.state.since_n));
    let (mut stopped, mut early_stop, mut data_ended) = (false, false, false);
    let mut tokens = resume.as_ref().map_or(0, |r| r.state.tokens);
    // Interleaving: each step takes the corpus furthest behind its share.
    let mut owed = resume.as_ref().map_or_else(|| vec![0f32; parts.len()], |r| r.state.owed.clone());
    let first = resume.as_ref().map_or(0, |r| r.state.step);
    let mut due = resume.as_ref().is_some_and(|r| r.state.due);
    drop(resume);
    let mut done = first;
    let mut timer = Timer::new(recovery.every, first);
    let mut ended = false;
    // Judges a measured checkpoint in order: accept it if it is better (and, in bicameral
    // reading, still uses Dense), report it, and say whether reading should stop early.
    let mut judge = |j: &mut ReadingJudge,
                     m: Measured,
                     observer: &mut dyn FnMut(&PretrainEvent)|
     -> Result<bool, String> {
        let (held_out_loss, reliance, per) = m.check;
        let (best_loss, best_reliance) = (j.best_loss, j.best_reliance);
        // Bicameral reading: a checkpoint that stopped using Dense is not accepted.
        let keeps_dense = !bicameral
            || best_reliance <= GUARDED_RELIANCE
            || reliance >= cfg.keep_dense_reliance * best_reliance;
        let improves = held_out_loss.is_finite() && held_out_loss < best_loss - cfg.min_loss_improvement;
        let accepted = improves && keeps_dense;
        let reason = if accepted {
            None
        } else if !improves {
            Some(format!("not better than {best_loss:.4} by at least {}", cfg.min_loss_improvement))
        } else {
            Some(format!(
                "better, but Dense's contribution fell from {best_reliance:.3} to {reliance:.3} (bicameral guard)"
            ))
        };
        if accepted {
            j.best_loss = held_out_loss;
            j.best_reliance = reliance;
            on_accepted(&m.model)?;
            j.best = Some(m.model);
            j.misses = 0;
        } else {
            j.misses += 1;
        }
        let part_evals: Vec<PartEvaluation> = parts
            .iter()
            .zip(&per)
            .zip(&prompts)
            .zip(m.samples)
            .map(|(((p, &(l, r)), prompt), sample)| PartEvaluation {
                name: p.name.clone(),
                category: p.category,
                held_out_loss: l,
                dense_reliance: r,
                sample_prompt: prompt.clone(),
                sample,
            })
            .collect();
        let e = Evaluation {
            step: m.step,
            tokens: m.tokens,
            train_loss: m.train_loss,
            held_out_loss,
            best_loss: j.best_loss,
            accepted,
            dense_reliance: reliance,
            sample_prompt: part_evals[0].sample_prompt.clone(),
            sample: part_evals[0].sample.clone(),
            parts: part_evals,
            reason,
        };
        observer(&PretrainEvent::Evaluated(e.clone()));
        j.evaluations.push(e);
        Ok(j.misses >= cfg.patience.max(1))
    };
    // The run's state for a recovery snapshot after `step` steps.
    let state_at = |j: &ReadingJudge,
                    step: u64,
                    rng: &Rng,
                    tokens: u64,
                    owed: &[f32],
                    since: (f64, usize),
                    due: bool,
                    stream: Vec<StreamPosition>|
     -> ReadingState {
        ReadingState {
            cfg: cfg.clone(),
            data,
            step,
            steps,
            tokens,
            rng: rng.state(),
            owed: owed.to_vec(),
            new_words,
            start_step,
            accepted_step: j.best.as_ref().map(|m| m.step).or(accepted_step),
            baseline_loss,
            baseline_dense_reliance,
            best_loss: j.best_loss,
            best_reliance: j.best_reliance,
            misses: j.misses,
            since_eval: since.0,
            since_n: since.1,
            due,
            evaluations: j.evaluations.clone(),
            stream,
        }
    };
    // Measures a checkpoint: held-out losses, Dense reliance and a sample per corpus.
    let measure = |model: Bicameral,
                   step: u64,
                   tokens: u64,
                   train_loss: f32,
                   measured: Option<Check>|
     -> Result<Measured, String> {
        let check = match measured {
            Some(c) => c,
            None => check(&model)?,
        };
        let samples = prompts.iter().map(|prompt| sample(&model, prompt)).collect();
        Ok(Measured { model, step, tokens, train_loss, check, samples })
    };

    // With GPU training the GPU measures the held-out losses and the CPU writes the samples
    // while the GPU keeps reading. Each check is judged before the next one starts; a check that
    // falls due while the previous one's samples are still being written starts as soon as that
    // one is judged (with GPU checks off it waits for that one; on the CPU, every check runs
    // inline when it falls due).
    let mut trainer = super::Trainer::new(&current);
    std::thread::scope(|scope| -> Result<(), String> {
        let mut pending: Option<std::thread::ScopedJoinHandle<'_, Result<Measured, String>>> = None;
        let join = |h: std::thread::ScopedJoinHandle<'_, Result<Measured, String>>| {
            h.join().map_err(|_| "A held-out check failed".to_string())?
        };
        let mut step = first;
        loop {
            if !one_pass && step >= steps {
                break;
            }
            if stop.load(Ordering::Acquire) {
                stopped = true;
                break;
            }
            let checked = pending.as_ref().is_some_and(|h| h.is_finished());
            if checked && judge(&mut j, join(pending.take().unwrap())?, observer)? {
                early_stop = true;
                break;
            }
            // Corpora with data left (a stream read once ends); the run ends with the last.
            let live: Vec<bool> = (0..parts.len()).map(|k| !feed.ended(k)).collect();
            if !live.contains(&true) {
                data_ended = true;
                break;
            }
            for ((o, s), _) in owed.iter_mut().zip(&shares).zip(&live).filter(|(_, &l)| l) {
                *o += s;
            }
            let k = (0..parts.len())
                .filter(|&k| live[k])
                .max_by(|&a, &b| owed[a].total_cmp(&owed[b]).then(b.cmp(&a)))
                .unwrap_or(0);
            owed[k] -= 1.;
            let rows = feed.rows(k, cfg.batch_size, window, &mut rng, stop, &mut |part| {
                observer(&PretrainEvent::Waiting { part })
            })?;
            if rows.is_empty() {
                // Stopped while waiting for data, or this corpus's stream ended.
                if stop.load(Ordering::Acquire) {
                    stopped = true;
                    break;
                }
                continue;
            }
            let lr = lr_schedule(step, cfg.learning_rate, warmup, steps, 0.1);
            let loss =
                trainer.step(&mut current, &rows, Ablation::default(), lr, focus_of(parts[k].stage))?;
            if !loss.is_finite() {
                return Err("Training diverged (loss is not finite); try a lower learning rate".into());
            }
            tokens += (rows.len() * window) as u64;
            since_eval += loss as f64;
            since_n += 1;
            observer(&PretrainEvent::Batch {
                step: step + 1,
                steps: steps.max(step + 1),
                tokens,
                loss,
                learning_rate: lr,
                part: k,
            });

            if (step + 1) % eval_every == 0 || step + 1 == steps {
                due = true;
            }
            // A check that falls due while the CPU is still writing the previous one's samples
            // waits until that one is judged; training does not (the last check always runs).
            if due && (pending.is_none() || step + 1 == steps || !super::gpu_checks()) {
                due = false;
                if let Some(h) = pending.take() {
                    if judge(&mut j, join(h)?, observer)? {
                        early_stop = true;
                        break;
                    }
                }
                trainer.sync(&mut current)?;
                let train_loss = (since_eval / since_n.max(1) as f64) as f32;
                since_eval = 0.;
                since_n = 0;
                let snapshot = current.clone();
                if trainer.on_gpu() {
                    // The held-out losses on the GPU (seconds), the samples on a CPU thread
                    // while the GPU keeps reading.
                    let mut per = Vec::new();
                    for rows in &probes {
                        let gpu = |abl| {
                            trainer
                                .gpu_loss(&current, rows, abl)
                                .unwrap_or_else(|| mean_loss_with(&current, rows, abl))
                        };
                        let l = gpu(Ablation::default())?;
                        let cut = gpu(Ablation { no_afferent: true, ..Ablation::default() })?;
                        per.push((l, cut - l));
                    }
                    let loss = per.iter().zip(&shares).map(|((l, _), s)| l * s).sum();
                    let rel = per.iter().zip(&shares).map(|((_, r), s)| r * s).sum();
                    let measured: Check = (loss, rel, per);
                    let measure = &measure;
                    pending = Some(
                        scope.spawn(move || measure(snapshot, step + 1, tokens, train_loss, Some(measured))),
                    );
                } else if judge(&mut j, measure(snapshot, step + 1, tokens, train_loss, None)?, observer)? {
                    early_stop = true;
                    break;
                }
            }
            done = step + 1;
            // A recovery snapshot, between checks (never while one is being measured).
            if recovery.wanted() && pending.is_none() && (one_pass || done < steps) && timer.due(done) {
                trainer.sync(&mut current)?;
                let state =
                    state_at(&j, done, &rng, tokens, &owed, (since_eval, since_n), due, feed.positions());
                recovery.take(Snapshot { model: &current, extra: None, state: &state, stopped: false })?;
                timer.reset(done);
            }
            step += 1;
        }
        // A stream read to its end: the last training is checked too.
        if data_ended && !early_stop {
            if let Some(h) = pending.take() {
                early_stop = judge(&mut j, join(h)?, observer)?;
            }
            if !early_stop && since_n > 0 {
                trainer.sync(&mut current)?;
                let train_loss = (since_eval / since_n as f64) as f32;
                since_eval = 0.;
                since_n = 0;
                let m = measure(current.clone(), done, tokens, train_loss, None)?;
                early_stop = judge(&mut j, m, observer)?;
            }
        }
        if let Some(h) = pending.take() {
            // The last checkpoint (or the one being checked when reading stopped) still counts.
            if judge(&mut j, join(h)?, observer)? {
                ended = true;
                early_stop |= !stopped;
            }
        }
        Ok(())
    })?;
    // Stopped by the user: a snapshot to continue from later (unless the last check ended the
    // run anyway).
    if stopped && !ended && recovery.wanted() {
        trainer.sync(&mut current)?;
        let state = state_at(&j, done, &rng, tokens, &owed, (since_eval, since_n), due, feed.positions());
        recovery.take(Snapshot { model: &current, extra: None, state: &state, stopped: true })?;
    }
    let ReadingJudge { best, best_loss, evaluations, .. } = j;
    let accepted = best.is_some();
    observer(&PretrainEvent::Finished { accepted, best_loss, tokens, stopped, early_stop });
    Ok(PretrainResult {
        model: best.unwrap_or_else(|| model.clone()),
        accepted,
        baseline_loss,
        best_loss,
        tokens,
        new_words: if accepted { new_words } else { 0 },
        evaluations,
        stopped,
        early_stop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reading samples: up to `SAMPLE_TOKENS` tokens of the model's own text, never starting
    /// with a line break; a conversation reply stops at its line break; longer than the old
    /// one-line, 40-token sample when the model keeps writing.
    #[test]
    fn samples_skip_leading_line_breaks_and_run_longer() {
        let model = Bicameral::load(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/compat/fixtures/nova2-step15000.nnova2"
        ))
        .unwrap();
        let old = |p: &str| super::super::eval::reply(&model, p, 40, Ablation::default()).unwrap();
        for prompt in [
            "Once upon a time, there was",
            "Genesis 14",
            "The cat",
            "U: hello\nN: ",
            "U: What is your name?\nN: ",
        ] {
            let s = sample(&model, prompt);
            assert!(!s.starts_with('\n') && !s.contains("<|endoftext|>"), "{prompt:?} -> {s:?}");
            assert!(model.tokenizer.encode(&s).unwrap().len() <= SAMPLE_TOKENS + 1);
            if prompt.ends_with("N: ") {
                assert!(!s.contains('\n'), "{prompt:?} -> {s:?}");
                assert_eq!(s, old(prompt).trim_end(), "a reply is unchanged");
            } else {
                // Never shorter than the old sample once a leading line break is skipped.
                assert!(s.len() + 1 >= old(prompt).trim().len(), "{prompt:?}: {s:?} vs {:?}", old(prompt));
            }
            eprintln!("{prompt:?} -> {s:?}");
        }
    }

    #[test]
    fn normalises_to_ascii() {
        let (t, dropped) =
            normalize_ascii("\u{201C}Caf\u{00E9}\u{201D} \u{2014} it\u{2019}s\u{2026}\r\n\u{4E2D}ok");
        assert_eq!(t, "\"Cafe\" - it's...\nok");
        assert_eq!(dropped, 1);
        assert!(t.is_ascii());
    }

    #[test]
    fn splits_stories_and_paragraphs() {
        let stories = "One day a cat sat down.\n<|endoftext|>\nTom saw a big red ball.\n\nHe was happy.\n<|endoftext|>\nx";
        assert_eq!(
            split_documents(stories),
            ["One day a cat sat down.", "Tom saw a big red ball.\nHe was happy."]
        );
        let book = "  First paragraph here.  \n\n\n\nSecond paragraph, longer.\n\nshort";
        assert_eq!(split_documents(book), ["First paragraph here.", "Second paragraph, longer."]);
    }

    #[test]
    fn held_out_split_is_stable() {
        let text: String = (0..300).map(|i| format!("Story number {i} is about a small dog.\n\n")).collect();
        let a = Corpus::prepare(&text);
        let b = Corpus::prepare(&text);
        assert_eq!(a.held_out, b.held_out);
        assert!(!a.held_out.is_empty() && a.held_out.len() < 60, "{}", a.held_out.len());
        assert!(a.train.iter().all(|d| !a.held_out.contains(d)));
    }
}
