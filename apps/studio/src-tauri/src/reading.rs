//! Reading (corpus pre-training): corpora on this device, downloads and conversion, practice
//! generated on this device, and the reading thread. Corpora are stored as
//! <app data>/corpora/<id>.{txt,json}; the training itself is
//! `yendory_engine::learn::corpus::pretrain_mix`.
use super::*;
use crate::filter::{ConversationFilter, FilterReport};
use crate::sources::{conversation_sources, gutenberg_book, screen_of, sources, Convert, Fetch, Source};
use std::time::Duration;
use yendory_engine::learn::autogrow::Check;
use yendory_engine::learn::corpus::{
    normalize_ascii, pretrain_mix_with, split_documents, Category, Corpus, MixPart, PretrainConfig,
    PretrainEvent, ReadingState, END_OF_TEXT,
};
use yendory_engine::learn::generate::{generate, Family, GenerateConfig};

/// Largest corpus kept on the device (downloads stop here; larger files are refused).
pub const MAX_CORPUS_BYTES: u64 = 400 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CorpusInfo {
    pub(crate) id: String,
    pub(crate) name: String,
    /// Download URL or the imported file's name.
    pub(crate) origin: String,
    pub(crate) license: String,
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
    pub(crate) documents: usize,
    pub(crate) held_out: usize,
    pub(crate) dropped_chars: usize,
    /// The download stopped at the size limit (the file continues beyond it).
    pub(crate) truncated: bool,
    pub(crate) added: u64,
    /// What kind of text it is (for mixing and bicameral reading).
    #[serde(default)]
    pub(crate) category: Category,
    /// How to credit the source.
    #[serde(default)]
    pub(crate) attribution: String,
    /// A downloaded conversation dataset: what the quality filter kept and left out (since
    /// 0.8.3: what the full filter would keep; the filter is applied when practice starts).
    #[serde(default)]
    pub(crate) filter: Option<FilterReport>,
    /// Downloaded since 0.8.3: every usable conversation is stored and the filter is applied at
    /// practice (earlier downloads were filtered as they downloaded).
    #[serde(default)]
    pub(crate) unfiltered: bool,
    /// The conversations the dataset itself flagged (LMSYS-Chat-1M), stored apart
    /// (`<id>.flagged.txt`) for when that filter is switched off.
    #[serde(default)]
    pub(crate) flagged: Option<FlaggedPart>,
    /// Imported on the Datasets page (0.8.8): where it came from, how it was mapped, and what the
    /// import left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) import: Option<crate::imports::ImportProvenance>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlaggedPart {
    pub(crate) documents: usize,
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
}

/// What a download brought: the text, whether it stopped at the size asked for, the filter's
/// counts, and the conversations the dataset flagged (kept apart; empty for most sources).
pub struct Fetched {
    pub text: Vec<u8>,
    pub truncated: bool,
    pub report: Option<FilterReport>,
    pub flagged: Vec<u8>,
}

/// One corpus of a reading, as recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadPartRecord {
    name: String,
    sha256: String,
    category: Category,
    share: f32,
    stage: Option<EducationStage>,
    license: String,
    attribution: String,
}

/// What a model has read, kept in its metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadRecord {
    corpus: String,
    sha256: String,
    /// The corpora of a mixed reading, with their shares, stages and licences.
    #[serde(default)]
    parts: Vec<ReadPartRecord>,
    /// "joint" or "bicameral".
    #[serde(default)]
    mode: String,
    tokens: u64,
    baseline_loss: f32,
    best_loss: f32,
    accepted: bool,
    new_words: usize,
    stopped: bool,
    time: u64,
}

fn corpora_dir(app: &AppHandle) -> Res<PathBuf> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?.join("corpora");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir)
}

impl ReadRecord {
    /// The fingerprints of every corpus read.
    pub(crate) fn sha256s(&self) -> Vec<&str> {
        std::iter::once(self.sha256.as_str()).chain(self.parts.iter().map(|p| p.sha256.as_str())).collect()
    }
}

pub(crate) fn corpus_path(app: &AppHandle, id: &str, ext: &str) -> Res<PathBuf> {
    Ok(corpora_dir(app)?.join(corpus_file(id, None, ext)?))
}

/// A part of a corpus kept beside it (`<id>.<part>.<ext>`: the conversations a dataset flagged).
pub(crate) fn corpus_part_path(app: &AppHandle, id: &str, part: &str, ext: &str) -> Res<PathBuf> {
    Ok(corpora_dir(app)?.join(corpus_file(id, Some(part), ext)?))
}

/// A corpus file's name: the id is 16 hex digits (its fingerprint), a part plain letters.
fn corpus_file(id: &str, part: Option<&str>, ext: &str) -> Res<String> {
    if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("Invalid corpus id: {id}"));
    }
    match part {
        Some(p) if p.is_empty() || !p.bytes().all(|b| b.is_ascii_lowercase()) => {
            Err(format!("Invalid corpus part: {p}"))
        }
        Some(p) => Ok(format!("{id}.{p}.{ext}")),
        None => Ok(format!("{id}.{ext}")),
    }
}

/// Checks and stores a corpus; the same text is stored once (its id is its fingerprint).
struct Provenance<'a> {
    origin: &'a str,
    license: &'a str,
    attribution: &'a str,
    category: Category,
}

fn store(
    app: &AppHandle,
    name: &str,
    from: &Provenance,
    bytes: Vec<u8>,
    truncated: bool,
    filter: Option<FilterReport>,
    flagged: Vec<u8>,
) -> Res<CorpusInfo> {
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let corpus = Corpus::prepare(&text);
    if from.category == Category::Conversation {
        // Conversations of your own may be few: one two-speaker conversation is enough (held-out
        // checks then come from the other datasets practised with it).
        let dialogues = corpus
            .train
            .iter()
            .chain(&corpus.held_out)
            .filter(|d| yendory_engine::learn::conversation::parse_dialogue(d).is_some())
            .count();
        if dialogues == 0 {
            return Err(format!(
                "{name}: no conversations found. Write each conversation as lines of `Name: what they say` \
                 (or `U:` / `N:`), with a blank line between conversations; JSON with \
                 role/content messages also works."
            ));
        }
    } else if corpus.train.is_empty() || corpus.held_out.is_empty() {
        return Err(format!(
            "{name}: too little text ({} documents). A corpus needs at least a few dozen documents \
             (stories or paragraphs separated by blank lines).",
            corpus.train.len() + corpus.held_out.len()
        ));
    }
    let sha256 = sha256_hex(text.as_bytes());
    let info = CorpusInfo {
        id: sha256[..16].to_string(),
        name: name.to_string(),
        origin: from.origin.to_string(),
        license: from.license.to_string(),
        attribution: from.attribution.to_string(),
        category: from.category,
        bytes: text.len() as u64,
        sha256,
        documents: corpus.train.len() + corpus.held_out.len(),
        held_out: corpus.held_out.len(),
        dropped_chars: corpus.dropped_chars,
        truncated,
        added: now(),
        unfiltered: filter.is_some(),
        filter,
        import: None,
        flagged: (!flagged.is_empty()).then(|| FlaggedPart {
            documents: String::from_utf8_lossy(&flagged).matches(END_OF_TEXT).count() + 1,
            bytes: flagged.len() as u64,
            sha256: sha256_hex(&flagged),
        }),
    };
    if !flagged.is_empty() {
        write_atomic(&corpus_part_path(app, &info.id, "flagged", "txt")?, &flagged)?;
    }
    write_atomic(&corpus_path(app, &info.id, "txt")?, text.as_bytes())?;
    write_atomic(
        &corpus_path(app, &info.id, "json")?,
        &serde_json::to_vec_pretty(&info).map_err(|e| e.to_string())?,
    )?;
    Ok(info)
}

/// A conversation dataset's conversations for practice (or reading): a downloaded one through the
/// chosen filters (its flagged part only when that filter is off), at most `cap` bytes; one of
/// your own as it is (never filtered), at most `cap` bytes. The stored files are checked against
/// their fingerprints. Returns the filter's counts for a downloaded dataset.
pub(crate) fn conversation_documents(
    app: &AppHandle,
    info: &CorpusInfo,
    choice: &crate::filter::FilterChoice,
    cap: Option<u64>,
) -> Res<(Vec<String>, Option<FilterReport>)> {
    let read = |path: PathBuf, sha: &str| -> Res<Vec<String>> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        if sha256_hex(text.as_bytes()) != sha {
            return Err(format!(
                "{}: the stored dataset does not match its fingerprint; download it again",
                info.name
            ));
        }
        let (ascii, _) = normalize_ascii(&text);
        Ok(split_documents(&ascii))
    };
    let docs = read(corpus_path(app, &info.id, "txt")?, &info.sha256)?;
    if info.filter.is_none() {
        let mut bytes = 0u64;
        let kept = docs
            .into_iter()
            .take_while(|d| {
                let go = cap.is_none_or(|c| bytes < c);
                bytes += d.len() as u64 + 16;
                go
            })
            .collect();
        return Ok((kept, None));
    }
    let flagged = match &info.flagged {
        Some(f) if !choice.flagged => read(corpus_part_path(app, &info.id, "flagged", "txt")?, &f.sha256)?,
        _ => Vec::new(),
    };
    let flagged_count = info.flagged.as_ref().map_or(0, |f| f.documents);
    let (kept, mut report) = crate::filter::select(
        docs.iter().map(String::as_str),
        flagged.iter().map(String::as_str),
        choice,
        cap,
    );
    // With that filter on, the flagged part is not read; it is still counted.
    if choice.flagged && flagged_count > 0 {
        report.read += flagged_count;
        report.flagged += flagged_count;
    }
    Ok((kept, Some(report)))
}

/// Stores an imported dataset (imports.rs) with where it came from.
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_imported(
    app: &AppHandle,
    name: &str,
    origin: &str,
    license: &str,
    category: Category,
    bytes: Vec<u8>,
    truncated: bool,
    filter: Option<FilterReport>,
    provenance: crate::imports::ImportProvenance,
) -> Res<CorpusInfo> {
    let from = Provenance { origin, license, attribution: "", category };
    let mut info = store(app, name, &from, bytes, truncated, filter, Vec::new())?;
    info.import = Some(provenance);
    write_atomic(
        &corpus_path(app, &info.id, "json")?,
        &serde_json::to_vec_pretty(&info).map_err(|e| e.to_string())?,
    )?;
    Ok(info)
}

pub(crate) fn load_info(app: &AppHandle, id: &str) -> Res<CorpusInfo> {
    let bytes = std::fs::read(corpus_path(app, id, "json")?).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

/// Streams `url` into memory, at most `limit` bytes. A download cut at the limit ends at the last
/// complete story (`<|endoftext|>`) or paragraph, so no document is torn in half.
/// How far a download is (sent to the pages with every update).
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    /// Bytes kept (text, or the documents that passed the quality filter) and the most that
    /// will be kept.
    pub received: u64,
    pub total: Option<u64>,
    /// Hugging Face datasets: rows read and the rows the dataset (split) has.
    pub rows: Option<u64>,
    pub rows_total: Option<u64>,
    /// Documents (conversations) kept.
    pub kept: Option<u64>,
    /// Parquet: the file (1-based) of the files, and its bytes on disk / size.
    pub file: Option<(usize, usize)>,
    pub file_bytes: Option<(u64, u64)>,
}

impl Progress {
    pub fn bytes(received: u64, total: Option<u64>) -> Self {
        Progress { received, total, ..Default::default() }
    }
}

/// "Finish now": the download running stops reading and keeps what it has (unlike Cancel).
pub(crate) static FINISH: AtomicBool = AtomicBool::new(false);
pub(crate) fn finishing() -> bool {
    FINISH.load(Ordering::Acquire)
}

pub fn fetch(
    agent: &ureq::Agent,
    url: &str,
    limit: u64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Res<(Vec<u8>, bool)> {
    let resp = agent.get(url).call().map_err(|e| format!("Download failed: {e}"))?;
    let total = resp.header("Content-Length").and_then(|v| v.parse::<u64>().ok());
    let mut reader = resp.into_reader();
    let mut data = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut truncated = false;
    let mut reported = 0;
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err("Download cancelled".into());
        }
        let n = reader.read(&mut buf).map_err(|e| format!("Download failed: {e}"))?;
        if n == 0 {
            break;
        }
        let room = (limit - data.len() as u64) as usize;
        data.extend_from_slice(&buf[..n.min(room)]);
        if data.len() as u64 - reported >= 1 << 20 {
            reported = data.len() as u64;
            progress(Progress::bytes(reported, total));
        }
        if data.len() as u64 >= limit || finishing() {
            truncated = total.is_none_or(|t| t > data.len() as u64);
            break;
        }
    }
    progress(Progress::bytes(data.len() as u64, total));
    if truncated {
        let cut = find_last(&data, END_OF_TEXT.as_bytes())
            .map(|i| i + END_OF_TEXT.len())
            .or_else(|| find_last(&data, b"\n\n"))
            .unwrap_or(data.len());
        data.truncate(cut);
    }
    Ok((data, truncated))
}

fn find_last(data: &[u8], needle: &[u8]) -> Option<usize> {
    data.windows(needle.len()).rposition(|w| w == needle)
}

pub(crate) fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .try_proxy_from_env(true)
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .user_agent(concat!("YendoryStudio/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// Paces requests to one server: a gap between requests that widens when the server says
/// "too many requests" (429), so a long download slows down instead of failing.
pub struct Pacer {
    pub(crate) gap: Duration,
    last: Option<std::time::Instant>,
}
impl Pacer {
    pub fn new() -> Self {
        Pacer { gap: Duration::from_millis(1000), last: None }
    }
}

/// Sleeps in short slices so a cancel is noticed. False if cancelled.
fn wait_for(time: Duration, cancel: &AtomicBool) -> bool {
    let until = std::time::Instant::now() + time;
    while std::time::Instant::now() < until {
        if cancel.load(Ordering::Acquire) || finishing() {
            return false;
        }
        std::thread::sleep(Duration::from_millis(200).min(until - std::time::Instant::now()));
    }
    !cancel.load(Ordering::Acquire)
}

/// The Hugging Face access token given in Studio (for gated datasets such as LMSYS-Chat-1M);
/// the `HF_TOKEN` environment variable is used when none is given.
static HF_TOKEN: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

pub(crate) fn hf_token() -> Option<String> {
    HF_TOKEN
        .read()
        .ok()
        .and_then(|t| t.clone())
        .or_else(|| std::env::var("HF_TOKEN").ok())
        .filter(|t| !t.trim().is_empty())
}

/// The token in use (loaded at start-up by credentials.rs; never sent to the page).
pub(crate) fn set_token_in_memory(token: Option<String>) {
    if let Ok(mut t) = HF_TOKEN.write() {
        *t = token.filter(|t| !t.trim().is_empty());
    }
}

/// Whether a Hugging Face token is set (the token itself is never sent back to the page).
#[tauri::command]
pub fn hf_token_set() -> bool {
    hf_token().is_some()
}

/// Stores the Hugging Face access token in the system's credential store (an empty one
/// disconnects: the token is removed). It is sent only to huggingface.co.
#[tauri::command]
pub fn set_hf_token(app: AppHandle, token: String) -> Res<bool> {
    let token = token.trim().to_string();
    if token.len() > 200 || token.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("That does not look like a Hugging Face access token".into());
    }
    if token.is_empty() {
        set_token_in_memory(None);
        crate::credentials::delete(&app)?;
    } else {
        crate::credentials::save(&app, &token)?;
        set_token_in_memory(Some(token));
    }
    Ok(hf_token().is_some())
}

/// The Hugging Face account the token belongs to, checked with Hugging Face (nothing secret is
/// sent back to the page).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HfAccount {
    /// A token is set; it was accepted; the account name, the token's name and its kind
    /// ("read", "write", "fineGrained").
    token: bool,
    valid: Option<bool>,
    name: Option<String>,
    token_name: Option<String>,
    role: Option<String>,
    /// Where the token is kept.
    kept: Option<String>,
    /// Why the check could not be made, or advice (a token that can write).
    note: Option<String>,
}

#[tauri::command]
pub async fn hf_account() -> HfAccount {
    tauri::async_runtime::spawn_blocking(account_now).await.unwrap_or_else(|e| HfAccount {
        token: hf_token().is_some(),
        valid: None,
        name: None,
        token_name: None,
        role: None,
        kept: None,
        note: Some(e.to_string()),
    })
}

fn account_now() -> HfAccount {
    let kept = crate::credentials::kept().map(|k| k.describe().to_string());
    let mut out =
        HfAccount { token: false, valid: None, name: None, token_name: None, role: None, kept, note: None };
    let Some(token) = hf_token() else { return out };
    out.token = true;
    let r = agent()
        .get("https://huggingface.co/api/whoami-v2")
        .set("Authorization", &format!("Bearer {}", token.trim()))
        .call();
    match r {
        Ok(r) => {
            let v: serde_json::Value =
                r.into_string().ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
            out.valid = Some(true);
            out.name = v.get("name").and_then(|n| n.as_str()).map(str::to_string);
            let t = v.get("auth").and_then(|a| a.get("accessToken"));
            out.token_name =
                t.and_then(|t| t.get("displayName")).and_then(|n| n.as_str()).map(str::to_string);
            out.role = t.and_then(|t| t.get("role")).and_then(|n| n.as_str()).map(str::to_string);
            if out.role.as_deref() == Some("write") {
                out.note = Some(
                    "This token can also change things on your account; downloading needs only a read token (Hugging Face → Settings → Access Tokens → New token → Read).".into(),
                );
            }
        }
        Err(ureq::Error::Status(401, _)) => {
            out.valid = Some(false);
            out.note = Some("Hugging Face did not accept the token: it may have expired, been revoked, or been mistyped. Make a new one and save it here.".into());
        }
        Err(e) => out.note = Some(format!("The token could not be checked now ({e})")),
    }
    out
}

/// Rate limited: the server kept answering 429 after every wait.
const RATE_LIMITED: &str = "the server is limiting downloads (too many requests)";

/// GETs JSON at the pacer's speed. When the server answers 429 it waits as long as the server
/// asks (Retry-After) or 30 s, doubling up to 5 minutes, for up to about 20 minutes, and
/// slows later requests down. Busy servers (5xx) and dropped connections are retried too.
/// `note` reports waiting (and `None` when downloading again).
pub(crate) fn get_json(
    agent: &ureq::Agent,
    url: &str,
    cancel: &AtomicBool,
    pacer: &mut Pacer,
    note: &mut dyn FnMut(Option<String>),
) -> Res<serde_json::Value> {
    let (mut limited_wait, mut limited_total) = (Duration::from_secs(30), Duration::ZERO);
    let (mut busy_wait, mut busy_tries) = (Duration::from_secs(2), 0);
    let mut waited = false;
    loop {
        if let Some(last) = pacer.last {
            let next = last + pacer.gap;
            let now = std::time::Instant::now();
            if next > now && !wait_for(next - now, cancel) {
                return Err("Download cancelled".into());
            }
        }
        if cancel.load(Ordering::Acquire) {
            return Err("Download cancelled".into());
        }
        pacer.last = Some(std::time::Instant::now());
        let mut request = agent.get(url);
        if let Some(token) = hf_token().filter(|_| url.contains("huggingface.co")) {
            request = request.set("Authorization", &format!("Bearer {}", token.trim()));
        }
        let wait = match request.call() {
            Ok(r) => {
                if waited {
                    note(None);
                }
                let text = r.into_string().map_err(|e| format!("Download failed: {e}"))?;
                return serde_json::from_str(&text).map_err(|e| format!("Download failed: {e}"));
            }
            Err(ureq::Error::Status(429, r)) => {
                if limited_total >= Duration::from_secs(20 * 60) {
                    return Err(format!("Download stopped: {RATE_LIMITED}. Try again later."));
                }
                let asked = r.header("Retry-After").and_then(|v| v.trim().parse::<u64>().ok());
                let wait =
                    asked.map(Duration::from_secs).unwrap_or(limited_wait).min(Duration::from_secs(600));
                limited_wait = (limited_wait * 2).min(Duration::from_secs(300));
                limited_total += wait;
                pacer.gap = (pacer.gap * 2).clamp(Duration::from_secs(2), Duration::from_secs(10));
                note(Some(format!(
                    "The server asked to slow down (too many requests). Waiting {} s, then continuing more slowly.",
                    wait.as_secs()
                )));
                wait
            }
            Err(ureq::Error::Status(403, _)) if url.contains("huggingface.co") && hf_token().is_some() => {
                return Err(format!(
                    "Download failed: Hugging Face refused access (403) for {url}. Your token works, but your account \
                     has not been given access to this gated dataset yet: open the dataset's page while signed in, \
                     accept its conditions, and wait for approval if it asks for one."
                ))
            }
            Err(ureq::Error::Status(401, _)) if url.contains("huggingface.co") => {
                return Err(format!(
                    "Download failed: the server answered 401 for {url}. The dataset is gated or private: \
                     accept its licence on its Hugging Face page while signed in, and give Studio an \
                     access token{}.",
                    if hf_token().is_some() { " (the token given was not accepted)" } else { "" }
                ))
            }
            // 501 "not implemented" is not a busy server: the dataset viewer does not serve this
            // dataset (for instance one built by a loading script). Asking again cannot help.
            Err(ureq::Error::Status(code, _)) if code < 500 || code == 501 => {
                return Err(format!("Download failed: the server answered {code} for {url}"))
            }
            Err(e) => {
                busy_tries += 1;
                if busy_tries > 5 {
                    return Err(format!("Download failed: {e}"));
                }
                note(Some(format!(
                    "The server did not answer ({e}). Trying again in {} s.",
                    busy_wait.as_secs()
                )));
                let w = busy_wait;
                busy_wait *= 2;
                w
            }
        };
        waited = true;
        if !wait_for(wait, cancel) {
            return Err("Download cancelled".into());
        }
    }
}

/// Documents from a Hugging Face dataset, page by page (100 rows), until `limit` bytes. The
/// limit is shared evenly between the configs (e.g. the 20 bAbI tasks). If the server stops
/// answering partway, what was downloaded is kept (marked as cut short).
#[allow(clippy::too_many_arguments)]
pub fn hf_documents(
    agent: &ureq::Agent,
    dataset: &str,
    configs: &[&str],
    split: &str,
    convert: &mut dyn FnMut(&serde_json::Value) -> Vec<String>,
    limit: u64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    note: &mut dyn FnMut(Option<String>),
) -> Res<(Vec<String>, bool)> {
    let rows_total = crate::hfparquet::split_rows(agent, dataset, configs, split, cancel);
    // The Parquet files when the dataset has them (about 100 times faster), else the viewer's
    // pages of 100 rows.
    if let Some(files) = crate::hfparquet::parquet_files(agent, dataset, configs, split, cancel, note) {
        let mut docs = Vec::new();
        match parquet_documents(
            agent, dataset, split, &files, configs, convert, limit, rows_total, cancel, progress, note,
            &mut docs,
        ) {
            Ok(truncated) => return Ok((docs, truncated)),
            Err(e) if cancel.load(Ordering::Acquire) => return Err(e),
            // Rows already read went through the filter: keep what passed rather than read them
            // again from the pages.
            Err(e) if !docs.is_empty() => {
                note(Some(format!("{e} Keeping the {} documents read so far.", docs.len())));
                return Ok((docs, true));
            }
            Err(e) => note(Some(format!(
                "The Parquet files could not be used ({e}); reading the row pages instead."
            ))),
        }
    }
    let mut docs = Vec::new();
    let mut truncated = false;
    let per_config = (limit / configs.len().max(1) as u64).max(1);
    let mut pacer = Pacer::new();
    let mut read = 0u64;
    for config in configs {
        let (mut used, mut offset) = (0u64, 0u64);
        loop {
            if finishing() {
                return Ok((docs, true));
            }
            let url = format!(
                "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
            );
            let page = match get_json(agent, &url, cancel, &mut pacer, note) {
                Ok(p) => p,
                Err(_) if finishing() => return Ok((docs, true)),
                Err(e) if !docs.is_empty() && !cancel.load(Ordering::Acquire) => {
                    note(Some(format!("{e} Keeping the {} documents downloaded so far.", docs.len())));
                    return Ok((docs, true));
                }
                Err(e) => return Err(e),
            };
            let rows = page.get("rows").and_then(|r| r.as_array()).cloned().unwrap_or_default();
            if rows.is_empty() {
                break;
            }
            for r in &rows {
                for d in convert(&r["row"]) {
                    used += d.len() as u64 + 16;
                    docs.push(d);
                }
            }
            offset += rows.len() as u64;
            read += rows.len() as u64;
            if docs.is_empty() && offset >= 3000 {
                // Nothing in this layout converts (or passes the filter): no point reading on.
                break;
            }
            progress(Progress {
                received: docs.iter().map(|d| d.len() as u64 + 16).sum::<u64>().min(limit),
                total: Some(limit),
                rows: Some(read),
                rows_total,
                kept: Some(docs.len() as u64),
                ..Default::default()
            });
            let rows_in = page.get("num_rows_total").and_then(|n| n.as_u64()).unwrap_or(0);
            if offset >= rows_in {
                break;
            }
            if used >= per_config {
                truncated = true;
                break;
            }
        }
    }
    Ok((docs, truncated))
}

/// Reads a split's Parquet files into `docs` (each file downloaded, read and deleted in turn).
/// Returns whether it stopped before the end (the limit, or "Finish now").
#[allow(clippy::too_many_arguments)]
fn parquet_documents(
    agent: &ureq::Agent,
    dataset: &str,
    split: &str,
    files: &[crate::hfparquet::ParquetFile],
    configs: &[&str],
    convert: &mut dyn FnMut(&serde_json::Value) -> Vec<String>,
    limit: u64,
    rows_total: Option<u64>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    note: &mut dyn FnMut(Option<String>),
    docs: &mut Vec<String>,
) -> Res<bool> {
    let per_config = (limit / configs.len().max(1) as u64).max(1);
    let (mut read, mut kept_bytes) = (0u64, 0u64);
    let mut used: std::collections::HashMap<&str, u64> = Default::default();
    let state = |read, kept_bytes: u64, docs: &Vec<String>, file, file_bytes| Progress {
        received: kept_bytes.min(limit),
        total: Some(limit),
        rows: Some(read),
        rows_total,
        kept: Some(docs.len() as u64),
        file,
        file_bytes,
    };
    for (i, f) in files.iter().enumerate() {
        if used.get(f.config.as_str()).copied().unwrap_or(0) >= per_config {
            continue;
        }
        if finishing() {
            return Ok(true);
        }
        let path = crate::hfparquet::temp_path(dataset, f, split);
        let at = Some((i + 1, files.len()));
        note(Some(format!("Downloading file {} of {} ({} MB)…", i + 1, files.len(), f.size >> 20)));
        let fetched =
            crate::hfparquet::download_to(agent, &f.url, &path, f.size, cancel, &finishing, &mut |b| {
                progress(state(read, kept_bytes, docs, at, Some((b, f.size))))
            });
        match fetched {
            Ok(()) => {}
            Err(_) if finishing() => return Ok(true),
            Err(e) => return Err(e),
        }
        note(Some(format!("Reading file {} of {}…", i + 1, files.len())));
        let room = per_config;
        let mut stop = false;
        let mut since = 0u64;
        let result = crate::hfparquet::for_each_row(&path, &mut |row| {
            for d in convert(row) {
                let n = d.len() as u64 + 16;
                *used.entry(f.config.as_str()).or_default() += n;
                kept_bytes += n;
                docs.push(d);
            }
            read += 1;
            since += 1;
            if since >= 2000 {
                since = 0;
                progress(state(read, kept_bytes, docs, at, Some((f.size, f.size))));
            }
            if cancel.load(Ordering::Acquire)
                || finishing()
                || used.get(f.config.as_str()).copied().unwrap_or(0) >= room
            {
                stop = true;
            }
            !stop
        });
        progress(state(read, kept_bytes, docs, at, Some((f.size, f.size))));
        match result {
            // Kept until the dataset is saved (run_download removes them), so a failure after
            // reading can be retried from the files on disk.
            Ok(_) => {}
            Err(e) => {
                // A damaged download: removed, so the next attempt fetches it again.
                let _ = std::fs::remove_file(&path);
                return Err(e);
            }
        }
        if cancel.load(Ordering::Acquire) {
            return Err("Download cancelled".into());
        }
        if finishing() {
            return Ok(true);
        }
        if docs.is_empty() && read >= 3000 {
            // Nothing in this layout converts (or passes the filter).
            return Ok(false);
        }
    }
    note(None);
    Ok(configs.iter().any(|c| used.get(c).copied().unwrap_or(0) >= per_config))
}

/// A dataset's training split as its dataset-viewer lists it (config, split): "train" (or
/// "train_sft"), the "default" config first. `None` when the dataset has no such split or the
/// viewer does not answer.
fn hf_train_split(
    agent: &ureq::Agent,
    dataset: &str,
    cancel: &AtomicBool,
    note: &mut dyn FnMut(Option<String>),
) -> Option<(String, String)> {
    let url = format!("https://datasets-server.huggingface.co/splits?dataset={dataset}");
    let page = get_json(agent, &url, cancel, &mut Pacer::new(), note).ok()?;
    let splits: Vec<(String, String)> = page
        .get("splits")?
        .as_array()?
        .iter()
        .filter_map(|s| Some((s.get("config")?.as_str()?.to_string(), s.get("split")?.as_str()?.to_string())))
        .collect();
    let rank = |(c, s): &(String, String)| {
        let split = match s.as_str() {
            "train" => 0,
            "train_sft" => 1,
            _ => 2,
        };
        (split, usize::from(c != "default"))
    };
    splits.into_iter().filter(|x| rank(x).0 < 2).min_by_key(rank)
}

/// Documents from a JSON-lines file.
fn jsonl_documents(
    agent: &ureq::Agent,
    url: &str,
    convert: Convert,
    limit: u64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Res<(Vec<String>, bool)> {
    let (bytes, truncated) = fetch(agent, url, limit, cancel, progress)?;
    let text = String::from_utf8_lossy(&bytes);
    let mut docs = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            docs.extend(convert(&v));
        }
    }
    Ok((docs, truncated))
}

/// Documents from Project Gutenberg books, one book after another, until `limit` bytes.
fn gutenberg_documents(
    agent: &ureq::Agent,
    books: &[(u32, &str)],
    limit: u64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Res<(Vec<String>, bool)> {
    let mut docs = Vec::new();
    let mut used = 0u64;
    for (i, (id, _)) in books.iter().enumerate() {
        if used >= limit {
            return Ok((docs, true));
        }
        if i > 0 {
            std::thread::sleep(Duration::from_millis(500)); // be gentle with gutenberg.org
        }
        let url = format!("https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt");
        let (bytes, _) = fetch(agent, &url, 8 << 20, cancel, &mut |_| {})?;
        for d in gutenberg_book(&String::from_utf8_lossy(&bytes)) {
            used += d.len() as u64 + 16;
            docs.push(d);
        }
        progress(Progress::bytes(used.min(limit), Some(limit)));
    }
    Ok((docs, false))
}

/// Downloads a source and converts it into documents (plain text sources are kept as they are).
/// Conversation datasets go through the quality filter (`filter`): its report comes back with the
/// text, and its counts are shown (`note`) as the download goes.
pub fn source_text(
    agent: &ureq::Agent,
    src: &Source,
    limit: u64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    note: &mut dyn FnMut(Option<String>),
) -> Res<Fetched> {
    let filtering = src.category == Category::Conversation;
    let filter = std::cell::RefCell::new(ConversationFilter::new());
    let screen = screen_of(src.id);
    let counts = std::cell::RefCell::new((0usize, None::<String>));
    // The conversations the dataset flagged, kept apart (at most as much as asked for).
    let flagged = std::cell::RefCell::new((Vec::<String>::new(), 0u64));
    // Rows are converted here and every usable conversation is kept; the full filter's counts
    // are noted every 500 rows (it is applied when practice starts).
    let process = |convert: Convert| {
        let (filter, counts, flagged) = (&filter, &counts, &flagged);
        move |row: &serde_json::Value| -> Vec<String> {
            if !filtering {
                return convert(row);
            }
            let mut f = filter.borrow_mut();
            let mut out = Vec::new();
            for t in f.take_all(row, screen, convert) {
                if t.screened {
                    let mut fl = flagged.borrow_mut();
                    if fl.1 < limit {
                        fl.1 += t.doc.len() as u64 + 16;
                        fl.0.push(t.doc);
                    }
                } else {
                    out.push(t.doc);
                }
            }
            let mut c = counts.borrow_mut();
            c.0 += 1;
            if c.0.is_multiple_of(500) {
                c.1 = Some(format!("Downloading every usable conversation; {}", f.report.estimate()));
            }
            out
        }
    };
    // The page's note is shared by the download (waiting, retries) and the filter's counts.
    let note = std::cell::RefCell::new(note);
    let say = |n: Option<String>| (*note.borrow_mut())(n);
    let flush = || {
        let pending = counts.borrow_mut().1.take();
        if let Some(n) = pending {
            say(Some(n));
        }
    };
    let progress = std::cell::RefCell::new(progress);
    let mut on_progress = |p: Progress| {
        (*progress.borrow_mut())(p);
        flush();
    };
    let (docs, truncated) = match src.fetch {
        Fetch::Text(url) => {
            let (text, truncated) = fetch(agent, url, limit, cancel, &mut on_progress)?;
            return Ok(Fetched { text, truncated, report: None, flagged: Vec::new() });
        }
        Fetch::HfRows { dataset, configs, split, convert } => {
            let mut p = process(convert);
            hf_documents(agent, dataset, configs, split, &mut p, limit, cancel, &mut on_progress, &mut |n| {
                say(n)
            })?
        }
        Fetch::JsonLines(url, convert) => {
            jsonl_documents(agent, url, convert, limit, cancel, &mut on_progress)?
        }
        Fetch::HfFirst { datasets, convert } => {
            // The first name that answers with data is used; why each other one failed is kept.
            let mut why = Vec::new();
            let mut found = None;
            let mut p = process(convert);
            for (dataset, config, split) in datasets {
                let mut tried = hf_documents(
                    agent,
                    dataset,
                    &[config],
                    split,
                    &mut p,
                    limit,
                    cancel,
                    &mut on_progress,
                    &mut |n| say(n),
                );
                // Refused: the dataset may publish other config or split names; use its own.
                if tried.as_ref().is_err_and(|e| e.contains("404")) && !cancel.load(Ordering::Acquire) {
                    if let Some((c, s)) = hf_train_split(agent, dataset, cancel, &mut |n| say(n)) {
                        if (c.as_str(), s.as_str()) != (*config, *split) {
                            tried = hf_documents(
                                agent,
                                dataset,
                                &[&c],
                                &s,
                                &mut p,
                                limit,
                                cancel,
                                &mut on_progress,
                                &mut |n| say(n),
                            );
                        }
                    }
                }
                match tried {
                    Ok((docs, cut)) if !docs.is_empty() => {
                        found = Some((docs, cut));
                        break;
                    }
                    Ok(_) => why.push(format!("{dataset}: no conversations in its rows passed")),
                    Err(e) if cancel.load(Ordering::Acquire) => return Err(e),
                    Err(e) => why.push(format!("{dataset}: {e}")),
                }
            }
            found.ok_or_else(|| format!("No copy of this dataset could be read ({})", why.join("; ")))?
        }
        Fetch::Gutenberg(books) => gutenberg_documents(agent, books, limit, cancel, &mut on_progress)?,
    };
    let report = filtering.then(|| filter.into_inner().report);
    let flagged = flagged.into_inner().0;
    if docs.is_empty() && flagged.is_empty() {
        return Err(match &report {
            Some(r) => format!("{}: no usable conversation in it ({})", src.name, r.summary()),
            None => format!("{}: nothing usable was downloaded", src.name),
        });
    }
    let join = |docs: Vec<String>| {
        if docs.is_empty() {
            return Vec::new();
        }
        let mut text = docs.join(&format!("\n{END_OF_TEXT}\n"));
        text.push('\n');
        text.into_bytes()
    };
    Ok(Fetched { text: join(docs), truncated, report, flagged: join(flagged) })
}

#[tauri::command]
pub fn corpus_sources() -> Vec<Source> {
    sources()
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FamilyInfo {
    id: Family,
    name: &'static str,
}

#[tauri::command]
pub fn practice_families() -> Vec<FamilyInfo> {
    Family::ALL.iter().map(|&f| FamilyInfo { id: f, name: f.name() }).collect()
}

/// Generates practice text on this device and stores it as a Reasoning corpus.
#[tauri::command]
pub async fn generate_corpus(
    app: AppHandle,
    families: Vec<Family>,
    difficulty: u8,
    mb: f32,
) -> Res<CorpusInfo> {
    if !(0.1..=200.).contains(&mb) || !(1..=3).contains(&difficulty) {
        return Err("Choose 0.1 to 200 MB and a difficulty of 1 to 3".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let cfg = GenerateConfig {
            families: families.clone(),
            difficulty,
            bytes: (mb * 1048576.) as usize,
            seed: now(),
        };
        let text = generate(&cfg)?;
        let kinds = if families.len() == Family::ALL.len() {
            "all kinds".to_string()
        } else {
            families.iter().map(|f| f.name()).collect::<Vec<_>>().join(", ")
        };
        let name = format!("Practice ({kinds}, difficulty {difficulty}, {mb} MB)");
        store(
            &app,
            &name,
            &Provenance {
                origin: "generated on this device",
                license: "Generated on this device (no restrictions)",
                attribution: "Yendory practice generator",
                category: Category::Reasoning,
            },
            text.into_bytes(),
            false,
            None,
            Vec::new(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn corpora(app: AppHandle) -> Res<Vec<CorpusInfo>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(corpora_dir(&app)?).map_err(|e| e.to_string())? {
        let name = entry.map_err(|e| e.to_string())?.file_name().to_string_lossy().to_string();
        if let Some(id) = name.strip_suffix(".json") {
            if let Ok(info) = load_info(&app, id) {
                out.push(info);
            }
        }
    }
    out.sort_by_key(|c| std::cmp::Reverse(c.added));
    Ok(out)
}

#[tauri::command]
pub fn delete_corpus(app: AppHandle, studio: State<Studio>, id: String) -> Res<Vec<CorpusInfo>> {
    not_teaching(&studio)?;
    for p in [
        corpus_path(&app, &id, "txt")?,
        corpus_part_path(&app, &id, "flagged", "txt")?,
        corpus_path(&app, &id, "json")?,
    ] {
        if p.exists() {
            std::fs::remove_file(p).map_err(|e| e.to_string())?;
        }
    }
    corpora(app)
}

#[tauri::command]
pub async fn import_corpus(app: AppHandle, category: Option<Category>) -> Res<Option<CorpusInfo>> {
    let Some(path) = app.dialog().file().add_filter("Plain text (.txt)", &["txt"]).blocking_pick_file()
    else {
        return Ok(None);
    };
    let name = display_name(&path);
    let bytes = read_picked(&app, &path, MAX_CORPUS_BYTES as usize)?;
    tauri::async_runtime::spawn_blocking(move || {
        let from = Provenance {
            origin: &name,
            license: "as supplied by you",
            attribution: "",
            category: category.unwrap_or_default(),
        };
        store(&app, &name, &from, bytes, false, None, Vec::new())
    })
    .await
    .map_err(|e| e.to_string())?
    .map(Some)
}

/// Conversations of your own from a file (.txt, .json or .jsonl; see
/// `sources::conversations_from_file`), stored as a conversation dataset.
#[tauri::command]
pub async fn import_conversations(app: AppHandle) -> Res<Option<CorpusInfo>> {
    let Some(path) = app
        .dialog()
        .file()
        .add_filter("Conversations (.txt, .json, .jsonl)", &["txt", "json", "jsonl"])
        .blocking_pick_file()
    else {
        return Ok(None);
    };
    let name = display_name(&path);
    let bytes = read_picked(&app, &path, MAX_CORPUS_BYTES as usize)?;
    tauri::async_runtime::spawn_blocking(move || {
        let text = crate::sources::conversations_from_file(&String::from_utf8_lossy(&bytes));
        store_own_conversations(&app, &name, text)
    })
    .await
    .map_err(|e| e.to_string())?
    .map(Some)
}

/// Conversations written or pasted in the Conversation page, stored as a dataset named `name`.
#[tauri::command]
pub async fn save_conversations(app: AppHandle, name: String, text: String) -> Res<CorpusInfo> {
    let name = name.trim().to_string();
    if name.is_empty() || name.len() > 80 {
        return Err("Give your conversations a name (up to 80 characters)".into());
    }
    if text.len() > MAX_CORPUS_BYTES as usize {
        return Err("That is more text than a dataset may hold".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let text = crate::sources::conversations_from_file(&text);
        store_own_conversations(&app, &name, text)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn store_own_conversations(app: &AppHandle, name: &str, text: String) -> Res<CorpusInfo> {
    let from = Provenance {
        origin: name,
        license: "as supplied by you",
        attribution: "",
        category: Category::Conversation,
    };
    store(app, name, &from, text.into_bytes(), false, None, Vec::new())
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DownloadEvent {
    source: String,
    #[serde(flatten)]
    progress: Progress,
    done: bool,
    error: Option<String>,
    corpus: Option<CorpusInfo>,
    /// Why the download is waiting (rate limit, busy server), or a note on the result.
    note: Option<String>,
}

/// One download: fetched, converted (and filtered), stored, with its events.
/// Returns the saved corpus's name, or why it did not finish.
pub(crate) fn run_download(app: &AppHandle, source: &str, max_mb: u64, cancel: &AtomicBool) -> Res<String> {
    let source = source.to_string();
    let emit = |e: DownloadEvent| {
        let _ = app.emit("corpus-download", e);
    };
    let Some(src) = sources().into_iter().chain(conversation_sources()).find(|s| s.id == source) else {
        return Err("Unknown corpus source".into());
    };
    let limit = (max_mb << 20).min(MAX_CORPUS_BYTES);
    // A fresh start, so the pages show it from the beginning.
    emit(DownloadEvent {
        source: source.clone(),
        progress: Progress::default(),
        done: false,
        error: None,
        corpus: None,
        note: None,
    });
    let last_note = std::cell::RefCell::new(None::<String>);
    FINISH.store(false, Ordering::Release);
    let mut progress = |progress: Progress| {
        emit(DownloadEvent {
            source: source.clone(),
            progress,
            done: false,
            error: None,
            corpus: None,
            note: None,
        })
    };
    let mut note = |n: Option<String>| {
        last_note.replace(n.clone());
        emit(DownloadEvent {
            source: source.clone(),
            progress: Progress::default(),
            done: false,
            error: None,
            corpus: None,
            note: Some(n.unwrap_or_default()),
        })
    };
    let result = source_text(&agent(), &src, limit, cancel, &mut progress, &mut note).and_then(
        |Fetched { text: bytes, truncated, report, flagged }| {
            let mb = bytes.len() as f64 / (1 << 20) as f64;
            let name =
                if truncated { format!("{} · first {mb:.0} MB", src.name) } else { src.name.to_string() };
            let from = Provenance {
                origin: src.page,
                license: src.license,
                attribution: src.attribution,
                category: src.category,
            };
            store(app, &name, &from, bytes, truncated, report, flagged)
        },
    );
    let (corpus, error) = match result {
        Ok(c) => (Some(c), None),
        // Paused, not cancelled: it continues when the queue is resumed.
        Err(_) if crate::downloads::pausing() => {
            (None, Some("Paused: it continues when the queue is resumed (a file being downloaded continues from where it stopped).".to_string()))
        }
        Err(e) => (None, Some(e)),
    };
    if corpus.is_some() {
        // Saved: the Parquet files downloaded for it are no longer needed.
        for d in crate::hfparquet::datasets_of(&src.fetch) {
            let _ = std::fs::remove_dir_all(crate::hfparquet::dataset_dir(d));
        }
    }
    let outcome = match (&corpus, &error) {
        (Some(c), _) => Ok(c.name.clone()),
        (_, Some(e)) => Err(e.clone()),
        _ => Err("nothing was saved".into()),
    };
    let note = match corpus.as_ref().and_then(|c| c.filter.as_ref()) {
        Some(r) => Some(format!(
            "Every usable conversation was kept; {}. The filters apply when practice starts (Train ▸ Conversation).",
            r.estimate()
        )),
        None => last_note.into_inner(),
    };
    emit(DownloadEvent { source, progress: Progress::default(), done: true, error, corpus, note });
    outcome
}

/// Stops the download running and keeps what it has downloaded (the next one then starts).
#[tauri::command]
pub fn finish_download() {
    FINISH.store(true, Ordering::Release);
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadOptions {
    /// The corpora to read and their shares of the batches.
    parts: Vec<ReadPart>,
    tokens: u64,
    batch_size: usize,
    learning_rate: f32,
    window: usize,
    grow_vocabulary: bool,
    max_words: usize,
    /// "joint" (the whole brain reads everything) or "bicameral" (each category in its stage).
    #[serde(default)]
    mode: String,
    /// Bicameral reading: the stage of each category ("dense", "transformer", "cooperative",
    /// "off"); categories not listed use the defaults (knowledge → Dense, conversation →
    /// Transformer, reasoning → Co-op, general → Transformer).
    #[serde(default)]
    stages: std::collections::BTreeMap<String, String>,
    /// Read each corpus once, to its end, instead of `tokens` (streamed reading).
    #[serde(default)]
    one_pass: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadPart {
    /// A corpus on this device, or (with `stream`) none.
    #[serde(default)]
    corpus_id: String,
    /// A dataset streamed while reading (streams.rs): its source id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stream: Option<String>,
    share: f32,
}

fn category_key(c: Category) -> &'static str {
    match c {
        Category::General => "general",
        Category::Knowledge => "knowledge",
        Category::Conversation => "conversation",
        Category::Reasoning => "reasoning",
    }
}

/// The stage a category is read in, in bicameral reading.
fn stage_for(options: &ReadOptions, c: Category) -> Res<Option<EducationStage>> {
    if options.mode != "bicameral" {
        return Ok(None);
    }
    let default = match c {
        Category::Knowledge => "dense",
        Category::Reasoning => "cooperative",
        Category::General | Category::Conversation => "transformer",
    };
    education_stage(Some(options.stages.get(category_key(c)).map(String::as_str).unwrap_or(default)))
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ReadFinished {
    pub(crate) model: Option<Meta>,
    pub(crate) accepted: bool,
    pub(crate) baseline_loss: f32,
    pub(crate) best_loss: f32,
    pub(crate) tokens: u64,
    pub(crate) stopped: bool,
    pub(crate) early_stop: bool,
    pub(crate) error: Option<String>,
    /// Automatic growth's decision after this run (models set to grow automatically).
    pub(crate) growth: Option<growth::AutoDecision>,
}

/// A reading checked and ready to run.
pub(crate) struct ReadingJob {
    infos: Vec<(CorpusInfo, f32, Option<EducationStage>)>,
    /// Datasets streamed while reading (after the corpora on this device, in this order).
    streams: Vec<(Source, f32, Option<EducationStage>)>,
    pub(crate) cfg: PretrainConfig,
    mode: &'static str,
    records: Vec<ReadPartRecord>,
    /// The options as given, and a description (for the run record).
    options: serde_json::Value,
    pub(crate) label: String,
}

/// Checks reading options (and that the corpora are on this device) for a model.
pub(crate) fn reading_job(
    app: &AppHandle,
    options: &ReadOptions,
    word_limit: Option<usize>,
) -> Res<ReadingJob> {
    if !(10_000..=2_000_000_000).contains(&options.tokens)
        || !(1..=128).contains(&options.batch_size)
        || !(options.learning_rate > 0. && options.learning_rate <= 0.01)
        || !(16..=yendory_engine::model::MAX_CONTEXT).contains(&options.window)
    {
        return Err("Choose 10,000 or more tokens, a batch size of 1-128, a learning rate up to 0.01 \
                    and a window of at least 16 tokens (it is cut to the model's context)"
            .into());
    }
    if options.parts.is_empty() || options.parts.len() > 12 {
        return Err("Choose 1 to 12 corpora to read".into());
    }
    if options.parts.iter().any(|p| !(p.share.is_finite() && p.share > 0.)) {
        return Err("Give every corpus a share above 0".into());
    }
    let mut infos = Vec::new();
    let mut streams = Vec::new();
    for p in &options.parts {
        if let Some(id) = &p.stream {
            let src = crate::streams::stream_sources()
                .into_iter()
                .find(|s| s.id == id.as_str())
                .ok_or_else(|| format!("{id} cannot be streamed"))?;
            let stage = stage_for(options, src.category)?;
            streams.push((src, p.share, stage));
        } else {
            let info = load_info(app, &p.corpus_id)?;
            let stage = stage_for(options, info.category)?;
            infos.push((info, p.share, stage));
        }
    }
    let cfg = PretrainConfig {
        tokens: options.tokens,
        batch_size: options.batch_size,
        learning_rate: options.learning_rate,
        window: options.window,
        grow_vocabulary: options.grow_vocabulary,
        max_words: options.max_words,
        word_limit,
        seed: now(),
        one_pass: options.one_pass,
        ..PretrainConfig::default()
    };
    let mode = if options.mode == "bicameral" { "bicameral" } else { "joint" };
    let records = infos
        .iter()
        .map(|(i, share, stage)| ReadPartRecord {
            name: i.name.clone(),
            sha256: i.sha256.clone(),
            category: i.category,
            share: *share,
            stage: *stage,
            license: i.license.clone(),
            attribution: i.attribution.clone(),
        })
        .chain(streams.iter().map(|(s, share, stage)| ReadPartRecord {
            name: s.name.into(),
            sha256: stream_key(s),
            category: s.category,
            share: *share,
            stage: *stage,
            license: s.license.into(),
            attribution: s.attribution.into(),
        }))
        .collect();
    let label = reading_label(app, options);
    let options = serde_json::to_value(options).map_err(|e| e.to_string())?;
    Ok(ReadingJob { infos, streams, cfg, mode, records, options, label })
}

/// A short description of a reading, for plans.
pub(crate) fn reading_label(app: &AppHandle, options: &ReadOptions) -> String {
    let names: Vec<String> = options
        .parts
        .iter()
        .map(|p| match &p.stream {
            Some(id) => crate::streams::stream_sources()
                .into_iter()
                .find(|s| s.id == id.as_str())
                .map_or_else(|| "(unknown dataset)".into(), |s| format!("{} (streamed)", s.name)),
            None => {
                load_info(app, &p.corpus_id).map(|i| i.name).unwrap_or_else(|_| "(missing corpus)".into())
            }
        })
        .collect();
    let length = if options.one_pass {
        "once through".into()
    } else {
        format!("{} tokens", tokens_text(options.tokens))
    };
    format!("Reading: {} · {length}", names.join(" + "))
}

/// Runs a reading on the open model (on the calling thread), saving every accepted checkpoint,
/// recording it in the model's metadata and history. `emit` receives every event.
///
/// The run has a record and recovery points (recovery.rs); with `ctx.resume` it continues a run
/// from its recovery point, with that run's own settings.
pub(crate) fn run_reading(
    app: &AppHandle,
    job: &ReadingJob,
    meta: Meta,
    model: Bicameral,
    stop: &AtomicBool,
    emit: &dyn Fn(&PretrainEvent),
    mut ctx: recovery::RunContext<ReadingState>,
) -> Res<ReadFinished> {
    let datasets = job
        .infos
        .iter()
        .map(|(i, ..)| recovery::DatasetRef { name: i.name.clone(), sha256: i.sha256.clone() })
        .chain(
            job.streams
                .iter()
                .map(|(s, ..)| recovery::DatasetRef { name: s.name.into(), sha256: stream_key(s) }),
        )
        .collect();
    let (live, resume) =
        recovery::live_run(app, "reading", &meta, &job.label, &job.options, datasets, &mut ctx)?;
    let out = guarded(|| read_with(app, job, meta, model, stop, emit, &live, resume));
    recovery::close_run(app, &live, out.as_ref().map(|f| f.stopped).map_err(String::as_str));
    out
}

#[allow(clippy::too_many_arguments)]
fn read_with(
    app: &AppHandle,
    job: &ReadingJob,
    meta: Meta,
    model: Bicameral,
    stop: &AtomicBool,
    emit: &dyn Fn(&PretrainEvent),
    live: &recovery::LiveRun,
    resume: Option<yendory_engine::learn::recovery::Resume<ReadingState>>,
) -> Res<ReadFinished> {
    let studio = app.state::<Studio>();
    let id = meta.id.clone();
    // A continued run keeps the settings it was started with (its seed among them).
    let cfg = resume.as_ref().map_or_else(|| job.cfg.clone(), |r| r.state.cfg.clone());
    let corpora: Vec<&CorpusInfo> = job.infos.iter().map(|(i, _, _)| i).collect();
    append_history(
        app,
        &meta.id,
        serde_json::json!({"type": "reading_started", "time": now(), "corpus": corpora.first(), "corpora": corpora,
            "parts": job.records, "mode": job.mode, "options": cfg, "run": live.id(),
            "resumedFrom": resume.as_ref().map(|r| r.state.step)}),
    );
    let current = Arc::new(Mutex::new(meta.clone()));
    let mut observer = |e: &PretrainEvent| {
        emit(e);
        if !matches!(e, PretrainEvent::Batch { .. }) {
            append_history(app, &id, serde_json::json!({"time": now(), "reading": e}));
        }
    };
    let mut on_accepted = |m: &Bicameral| -> Res<()> {
        let mut meta = current.lock().unwrap();
        refresh_meta(&mut meta, m);
        let archive = with_active(&studio, |a| Ok(a.archive.clone())).unwrap_or_default();
        save_all(app, &meta, m, &archive)?;
        if let Some(a) = studio.active.lock().unwrap().as_mut().filter(|a| a.meta.id == meta.id) {
            a.model = m.clone();
            a.meta = meta.clone();
        }
        Ok(())
    };
    let mut on_snapshot = |s: yendory_engine::learn::recovery::Snapshot<'_, ReadingState>| {
        live.snapshot(app, &s, (s.state.step, s.state.steps, s.state.tokens));
        Ok(())
    };
    let mut recovery = yendory_engine::learn::recovery::Recovery {
        every: yendory_engine::learn::recovery::RecoveryEvery {
            seconds: recovery::interval_minutes(app) * 60,
            steps: 0,
        },
        on_snapshot: Some(&mut on_snapshot),
        resume,
    };
    let r = if job.streams.is_empty() && !cfg.one_pass {
        let parts = stored_parts(app, job)?;
        pretrain_mix_with(&model, &parts, &cfg, &mut observer, &mut on_accepted, stop, &mut recovery)?
    } else {
        let parts = stream_parts(app, job)?;
        yendory_engine::learn::stream::pretrain_stream_with(
            &model,
            parts,
            &cfg,
            &mut observer,
            &mut on_accepted,
            stop,
            &mut recovery,
        )?
    };
    drop(recovery);
    let mut meta = current.lock().unwrap().clone();
    meta.read.push(ReadRecord {
        corpus: job.infos.iter().map(|(i, _, _)| i.name.as_str()).collect::<Vec<_>>().join(" + "),
        sha256: job.infos[0].0.sha256.clone(),
        parts: job.records.clone(),
        mode: job.mode.into(),
        tokens: r.tokens,
        baseline_loss: r.baseline_loss,
        best_loss: r.best_loss,
        accepted: r.accepted,
        new_words: r.new_words,
        stopped: r.stopped,
        time: now(),
    });
    write_meta(&model_dir(app, &meta.id)?, &meta)?;
    let mut decision = None;
    if let Some(a) = studio.active.lock().unwrap().as_mut().filter(|a| a.meta.id == meta.id) {
        a.meta = meta.clone();
        // A safe boundary: the run is over and nothing else trains until it is reported.
        if !r.stopped {
            let checks: Vec<Check> = r
                .evaluations
                .iter()
                .map(|e| Check { train_loss: e.train_loss, held_out_loss: e.held_out_loss })
                .collect();
            let dir = model_dir(app, &meta.id)?;
            decision =
                growth::automatic_after_reading(&dir, a, &checks, r.early_stop, cfg.batch_size, cfg.window);
            meta = a.meta.clone();
        }
    }
    append_history(
        app,
        &id,
        serde_json::json!({"type": "reading_finished", "time": now(), "accepted": r.accepted,
            "tokens": r.tokens, "stopped": r.stopped, "error": null, "run": live.id()}),
    );
    Ok(ReadFinished {
        growth: decision,
        model: Some(meta),
        accepted: r.accepted,
        baseline_loss: r.baseline_loss,
        best_loss: r.best_loss,
        tokens: r.tokens,
        stopped: r.stopped,
        early_stop: r.early_stop,
        error: None,
    })
}

/// What a streamed reading records for a streamed dataset (in place of a corpus's fingerprint).
fn stream_key(s: &Source) -> String {
    format!("stream:{}", s.id)
}

/// A stored corpus's text as reading reads it (checked against its fingerprint). A conversation
/// dataset downloaded whole (0.8.3) is read through the full quality filter, as conversation
/// downloads always were.
fn stored_text(app: &AppHandle, info: &CorpusInfo) -> Res<String> {
    let path = corpus_path(app, &info.id, "txt")?;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    if sha256_hex(text.as_bytes()) != info.sha256 {
        return Err(format!(
            "{}: the stored corpus does not match its fingerprint; download or import it again",
            info.name
        ));
    }
    if info.category == Category::Conversation && info.unfiltered {
        let (docs, _) = conversation_documents(app, info, &Default::default(), None)?;
        return Ok(docs.join(&format!("\n{END_OF_TEXT}\n")));
    }
    Ok(text)
}

/// A reading's stored corpora, prepared (training and held-out documents).
fn stored_parts(app: &AppHandle, job: &ReadingJob) -> Res<Vec<MixPart>> {
    job.infos
        .iter()
        .map(|(info, share, stage)| {
            Ok(MixPart {
                name: info.name.clone(),
                category: info.category,
                corpus: Corpus::prepare(&stored_text(app, info)?),
                share: *share,
                stage: *stage,
            })
        })
        .collect()
}

/// A streamed reading's parts: stored corpora in chunks, then the streamed datasets.
fn stream_parts(app: &AppHandle, job: &ReadingJob) -> Res<Vec<yendory_engine::learn::stream::StreamPart>> {
    use yendory_engine::learn::stream::StreamPart;
    let mut parts = Vec::new();
    for (info, share, stage) in &job.infos {
        let docs = split_documents(&normalize_ascii(&stored_text(app, info)?).0);
        parts.push(StreamPart {
            name: info.name.clone(),
            category: info.category,
            share: *share,
            stage: *stage,
            source: Box::new(crate::streams::StoredChunks { id: info.sha256.clone(), docs }),
        });
    }
    for (src, share, stage) in &job.streams {
        parts.push(StreamPart {
            name: src.name.into(),
            category: src.category,
            share: *share,
            stage: *stage,
            source: Box::new(crate::streams::HfStream::new(app, src)?),
        });
    }
    Ok(parts)
}

#[tauri::command]
pub fn read_corpus(app: AppHandle, studio: State<Studio>, options: ReadOptions) -> Res<()> {
    let (meta, model) = with_active(&studio, |a| Ok((a.meta.clone(), a.model.clone())))?;
    let job = reading_job(&app, &options, meta.word_limit)?;
    recovery::no_unfinished_runs(&app, &meta.id, None)?;
    start_reading(app, &studio, job, meta, model, recovery::RunContext::new())
}

/// Starts a reading (new, or continuing a run) on its own thread.
pub(crate) fn start_reading(
    app: AppHandle,
    studio: &Studio,
    job: ReadingJob,
    meta: Meta,
    model: Bicameral,
    ctx: recovery::RunContext<ReadingState>,
) -> Res<()> {
    if studio.teaching.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return Err("Already teaching or reading".into());
    }
    studio.stop.store(false, Ordering::Release);
    let stop = studio.stop.clone();
    std::thread::spawn(move || {
        let studio = app.state::<Studio>();
        let id = meta.id.clone();
        let emit = |e: &PretrainEvent| {
            let _ = app.emit("read-event", e);
        };
        let finished = run_reading(&app, &job, meta, model, &stop, &emit, ctx).unwrap_or_else(|e| {
            append_history(
                &app,
                &id,
                serde_json::json!({"type": "reading_finished", "time": now(), "error": e}),
            );
            ReadFinished {
                model: None,
                accepted: false,
                baseline_loss: 0.,
                best_loss: 0.,
                tokens: 0,
                stopped: false,
                early_stop: false,
                error: Some(e),
                growth: None,
            }
        });
        studio.teaching.store(false, Ordering::Release);
        if let Some(n) = yendory_engine::learn::take_device_notice() {
            let _ = app.emit("device-notice", n);
        }
        let _ = app.emit("read-finished", &finished);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// Serves `body` once over plain HTTP on localhost.
    fn serve(body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let _ =
                write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(&body);
        });
        format!("http://{addr}/stories.txt")
    }

    /// A server that answers 429 (asking to wait 1 s) `limited` times, then serves JSON.
    fn rate_limited(limited: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for i in 0..=limited {
                let (mut s, _) = listener.accept().unwrap();
                let mut req = [0u8; 1024];
                let _ = s.read(&mut req);
                let _ = if i < limited {
                    write!(s, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                } else {
                    write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{{\"rows\":[]}}"
                    )
                };
            }
        });
        format!("http://{addr}/rows")
    }

    #[test]
    fn corpus_files_are_named_safely() {
        assert_eq!(corpus_file("0123456789abcdef", None, "txt").unwrap(), "0123456789abcdef.txt");
        assert_eq!(
            corpus_file("0123456789abcdef", Some("flagged"), "txt").unwrap(),
            "0123456789abcdef.flagged.txt"
        );
        assert!(corpus_file("0123456789abcdef.flagged", None, "txt").is_err());
        assert!(corpus_file("0123456789abcdef", Some("../x"), "txt").is_err());
        assert!(corpus_file("../../etc/passwd", None, "txt").is_err());
    }

    #[test]
    fn waits_out_rate_limits_and_slows_down() {
        let local = ureq::AgentBuilder::new().build();
        let mut pacer = Pacer::new();
        let mut notes = Vec::new();
        let started = std::time::Instant::now();
        let page =
            get_json(&local, &rate_limited(2), &AtomicBool::new(false), &mut pacer, &mut |n| notes.push(n))
                .unwrap();
        assert_eq!(page["rows"], serde_json::json!([]));
        assert!(started.elapsed() >= Duration::from_secs(2), "it waited as the server asked");
        assert_eq!(notes.len(), 3, "{notes:?}");
        assert!(notes[0].as_deref().unwrap().contains("Waiting 1 s"));
        assert_eq!(notes[2], None, "the note clears when downloading continues");
        assert!(pacer.gap >= Duration::from_secs(2), "later requests are spaced further apart");
        // Cancelling while waiting stops at once.
        let cancel = AtomicBool::new(true);
        assert!(get_json(&local, &rate_limited(5), &cancel, &mut Pacer::new(), &mut |_| {}).is_err());
    }

    fn stories(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| format!("Story {i}: a cat found a hat.\n<|endoftext|>\n"))
            .collect::<String>()
            .into_bytes()
    }

    #[test]
    fn downloads_whole_files_and_cuts_partial_ones_at_a_story_boundary() {
        let local = ureq::AgentBuilder::new().build();
        let body = stories(100);
        let (all, truncated) =
            fetch(&local, &serve(body.clone()), 1 << 20, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert_eq!((all, truncated), (body.clone(), false));
        let (part, truncated) =
            fetch(&local, &serve(body.clone()), 1000, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert!(truncated && part.len() <= 1000 && part.ends_with(END_OF_TEXT.as_bytes()));
        assert!(body.starts_with(&part));
        let cancelled = fetch(&local, &serve(body), 1 << 20, &AtomicBool::new(true), &mut |_| {});
        assert!(cancelled.is_err());
    }

    /// Downloads a little of every source through the real code path and shows what the model
    /// will read (network; run in CI with `--ignored`).
    #[test]
    #[ignore]
    fn sources_are_reachable_and_convert() {
        let mut failed = Vec::new();
        for src in sources().into_iter().chain(conversation_sources()) {
            // A gated dataset needs an access token (HF_TOKEN), which CI does not have.
            if src.id == "lmsys-chat" && hf_token().is_none() {
                println!("SKIPPED {}: gated, and no HF_TOKEN is set", src.id);
                continue;
            }
            if std::env::var("SOURCES").is_ok_and(|only| !only.split(',').any(|id| id == src.id)) {
                continue;
            }
            let limit = match src.fetch {
                Fetch::Gutenberg(_) => 200_000,
                _ => 300_000,
            };
            match source_text(&agent(), &src, limit, &AtomicBool::new(false), &mut |_| {}, &mut |n| {
                if let Some(n) = n {
                    println!("{n}");
                }
            }) {
                Ok(Fetched { text: bytes, truncated, report, .. }) => {
                    if let Some(r) = &report {
                        println!("{}: {}", src.id, r.summary());
                    }
                    let text = String::from_utf8_lossy(&bytes);
                    let corpus = Corpus::prepare(&text);
                    let first = corpus.train.first().cloned().unwrap_or_default();
                    println!(
                        "OK {}: {} bytes, {} documents ({} held out), truncated {truncated}, {} dropped characters\n--- first document ---\n{}\n",
                        src.id,
                        bytes.len(),
                        corpus.train.len() + corpus.held_out.len(),
                        corpus.held_out.len(),
                        corpus.dropped_chars,
                        &first[..first.len().min(700)]
                    );
                    if corpus.train.is_empty() || corpus.held_out.is_empty() {
                        failed.push(format!("{}: too few documents", src.id));
                    }
                    if conversation_sources().iter().any(|c| c.id == src.id) {
                        let parsed = corpus
                            .train
                            .iter()
                            .filter(|d| yendory_engine::learn::conversation::parse_dialogue(d).is_some())
                            .count();
                        println!(
                            "{}: {parsed} of {} documents are two-speaker dialogues",
                            src.id,
                            corpus.train.len()
                        );
                        if parsed * 2 < corpus.train.len() {
                            failed.push(format!("{}: only {parsed} dialogues", src.id));
                        }
                    }
                }
                Err(e) => failed.push(format!("{}: {e}", src.id)),
            }
        }
        assert!(failed.is_empty(), "{failed:#?}");
    }

    /// Times a filtered conversation download from the Parquet files (network; `--ignored`).
    /// UltraChat is assistant-style, so the filter keeps few rows and the whole split is read.
    #[test]
    #[ignore]
    fn parquet_download_speed() {
        let id = std::env::var("SOURCE").unwrap_or_else(|_| "ultrachat".into());
        let src = conversation_sources().into_iter().find(|s| s.id == id).unwrap();
        let started = std::time::Instant::now();
        let mut last = Progress::default();
        let Fetched { text: bytes, truncated, report, .. } =
            source_text(&agent(), &src, 200 << 20, &AtomicBool::new(false), &mut |p| last = p, &mut |n| {
                if let Some(n) = n {
                    println!("{n}");
                }
            })
            .unwrap();
        println!(
            "{id}: {:.0} s, {:?} rows of {:?}, kept {:?} documents ({} bytes), truncated {truncated}; {}",
            started.elapsed().as_secs_f64(),
            last.rows,
            last.rows_total,
            last.kept,
            bytes.len(),
            report.map(|r| r.summary()).unwrap_or_default()
        );
        assert!(last.rows.unwrap_or(0) > 10_000);
    }

    /// Checks the real TinyStories download (network; run in CI with `--ignored`).
    #[test]
    #[ignore]
    fn tinystories_is_reachable() {
        let src = &sources()[0];
        let Fetched { text: bytes, truncated, .. } =
            source_text(&agent(), src, 1 << 20, &AtomicBool::new(false), &mut |_| {}, &mut |_| {}).unwrap();
        assert!(truncated);
        let corpus = Corpus::prepare(&String::from_utf8_lossy(&bytes));
        println!(
            "{} documents, {} held out, {} dropped characters",
            corpus.train.len() + corpus.held_out.len(),
            corpus.held_out.len(),
            corpus.dropped_chars
        );
        assert!(corpus.train.len() > 500 && !corpus.held_out.is_empty());
        let card = agent()
            .get("https://huggingface.co/datasets/roneneldan/TinyStories/raw/main/README.md")
            .call()
            .unwrap()
            .into_string()
            .unwrap();
        let license =
            card.lines().find(|l| l.trim_start().starts_with("license")).unwrap_or("license: (not stated)");
        println!("dataset card: {license}");
    }
}
