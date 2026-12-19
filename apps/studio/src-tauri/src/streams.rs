//! Streamed datasets (0.9.9): Reading reads a Hugging Face dataset while it downloads, instead of
//! downloading all of it first (`yendory_engine::learn::stream` on yendory-hub does the reading).
//!
//! - **Chunks.** A dataset's rows, in its Parquet files' order, are cut into chunks of a fixed
//!   number of rows (about 4 MB of text each, `chunk_rows`); chunk `i` is always the same rows,
//!   so a stopped or crashed reading continues where it was.
//! - **Ahead.** While Nova reads one file, the next is downloaded in the background; the Engine
//!   asks for chunks a group ahead of training. When a download falls behind, reading waits and
//!   the page says so.
//! - **Cache.** Downloaded files stay in `<app data>/streams` up to the limit in Global Settings
//!   (`streamCacheGb`, 20 GB unless changed); past it the files used longest ago are deleted
//!   (never the one being read or the next). A second pass, or a resumed reading, reads cached
//!   files without downloading them again.
//! - **Conversations** go through the quality filter as downloads do, without the duplicate check
//!   (which would make a chunk depend on what was read before it); conversations the dataset
//!   itself flagged are left out.
use super::*;
use crate::hfparquet::{download_to, parquet_files, split_rows};
use crate::sources::{Convert, Fetch, Source};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::reader::RowIter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use yendory_engine::learn::corpus::Category;
use yendory_engine::learn::stream::ChunkSource;

/// The cache limit unless Global Settings says otherwise.
pub(crate) const DEFAULT_CACHE_GB: u64 = 20;

/// The cache limit in bytes.
pub(crate) fn cache_limit(app: &AppHandle) -> u64 {
    cache_gb(app) << 30
}

fn cache_gb(app: &AppHandle) -> u64 {
    read_settings(app).get("streamCacheGb").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_CACHE_GB).min(10_000)
}

pub(crate) fn streams_dir(app: &AppHandle) -> Res<PathBuf> {
    Ok(app.path().app_data_dir().map_err(|e| e.to_string())?.join("streams"))
}

/// Rows of a chunk by kind of text: about 4 MB (web pages and articles run to a few KB a row,
/// conversations to about 2 KB, questions with answers to a few hundred bytes).
pub(crate) fn chunk_rows(category: Category) -> u64 {
    match category {
        Category::General | Category::Knowledge => 1000,
        Category::Conversation => 2000,
        Category::Reasoning => 8000,
    }
}

/// Hugging Face datasets without Parquet files (checked on the dataset viewer): bAbI is an old
/// script dataset, read only through the viewer's row pages.
const NO_PARQUET: [&str; 1] = ["babi"];

/// The datasets that can be streamed: those read from Hugging Face's Parquet files.
pub(crate) fn streamable(s: &Source) -> bool {
    matches!(s.fetch, Fetch::HfRows { .. } | Fetch::HfFirst { .. }) && !NO_PARQUET.contains(&s.id)
}

fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect()
}

/// What the cache knows of a dataset: its files (to read cached ones without a connection) and
/// their rows (counted once, when each was first downloaded).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Manifest {
    files: Vec<ManifestFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ManifestFile {
    config: String,
    url: String,
    size: u64,
    filename: String,
    rows: Option<u64>,
}

/// Download progress of a stream's file, for the Reading page.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct StreamProgress {
    name: String,
    file: usize,
    files: usize,
    received: u64,
    size: u64,
}

/// A file being downloaded in the background (the one after the file being read).
struct Ahead {
    file: usize,
    handle: JoinHandle<Res<()>>,
}

/// The file being read, open at a row.
struct Open {
    file: usize,
    next: u64,
    rows: RowIter<'static>,
}

/// A Hugging Face dataset read chunk by chunk.
type OnProgress = Arc<dyn Fn(StreamProgress) + Send + Sync>;

pub(crate) struct HfStream {
    progress: OnProgress,
    name: String,
    id: String,
    split: String,
    category: Category,
    convert: Convert,
    screen: Option<crate::sources::Screen>,
    rows_per_chunk: u64,
    dir: PathBuf,
    root: PathBuf,
    limit: u64,
    agent: ureq::Agent,
    manifest: Manifest,
    open: Option<Open>,
    ahead: Option<Ahead>,
    /// Ends background downloads when the reading ends.
    cancel: Arc<AtomicBool>,
    /// Bytes of documents per row, measured on the first chunk.
    bytes_per_row: Option<f64>,
    total_rows: Option<u64>,
}

impl Drop for HfStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl HfStream {
    /// The stream of source `s`: its Parquet files from Hugging Face (or, without a connection,
    /// the cache's list of them).
    pub(crate) fn new(app: &AppHandle, s: &Source) -> Res<HfStream> {
        let app2 = app.clone();
        let progress: OnProgress = Arc::new(move |p| {
            let _ = app2.emit("stream-progress", p);
        });
        HfStream::with(s, streams_dir(app)?, cache_limit(app), progress)
    }

    /// The stream of source `s` with its cache in `root` (at most `limit` bytes).
    pub(crate) fn with(s: &Source, root: PathBuf, limit: u64, progress: OnProgress) -> Res<HfStream> {
        let candidates: Vec<(String, Vec<String>, String)> = match s.fetch {
            Fetch::HfRows { dataset, configs, split, .. } => {
                vec![(dataset.into(), configs.iter().map(|c| c.to_string()).collect(), split.into())]
            }
            Fetch::HfFirst { datasets, .. } => datasets
                .iter()
                .map(|(d, c, sp)| (d.to_string(), vec![c.to_string()], sp.to_string()))
                .collect(),
            _ => return Err(format!("{} cannot be streamed (it is not read from Parquet files)", s.name)),
        };
        let convert = match s.fetch {
            Fetch::HfRows { convert, .. } | Fetch::HfFirst { convert, .. } => convert,
            _ => unreachable!("checked above"),
        };
        let agent = crate::reading::agent();
        let never = AtomicBool::new(false);
        let mut chosen = None;
        for (dataset, configs, split) in &candidates {
            let dir = root.join(safe(dataset));
            let refs: Vec<&str> = configs.iter().map(String::as_str).collect();
            let listed = parquet_files(&agent, dataset, &refs, split, &never, &mut |_| {});
            let mut manifest = read_manifest(&dir);
            match listed {
                Some(files) => {
                    // Rows already counted are kept for files that did not change.
                    let known: std::collections::HashMap<String, (u64, Option<u64>)> = manifest
                        .files
                        .iter()
                        .map(|f| (format!("{}/{}", f.config, f.filename), (f.size, f.rows)))
                        .collect();
                    manifest.files = files
                        .into_iter()
                        .map(|f| {
                            let rows = known
                                .get(&format!("{}/{}", f.config, f.filename))
                                .filter(|(size, _)| *size == f.size)
                                .and_then(|(_, r)| *r);
                            ManifestFile {
                                config: f.config,
                                url: f.url,
                                size: f.size,
                                filename: f.filename,
                                rows,
                            }
                        })
                        .collect();
                    write_manifest(&dir, &manifest);
                }
                None if !manifest.files.is_empty() => {}
                None => continue,
            }
            chosen = Some((dataset.clone(), configs.clone(), split.clone(), dir, manifest));
            break;
        }
        let Some((dataset, configs, split, dir, manifest)) = chosen else {
            return Err(format!(
                "{}: Hugging Face does not list its Parquet files (check the connection), and none are cached",
                s.name
            ));
        };
        let rows_per_chunk = chunk_rows(s.category);
        let refs: Vec<&str> = configs.iter().map(String::as_str).collect();
        let total_rows = split_rows(&agent, &dataset, &refs, &split, &never);
        Ok(HfStream {
            progress,
            name: s.name.into(),
            id: format!("hf:{dataset}:{}:{split}:rows{rows_per_chunk}", configs.join("+")),
            split,
            category: s.category,
            convert,
            screen: crate::sources::screen_of(s.id),
            rows_per_chunk,
            dir,
            root,
            limit,
            agent,
            manifest,
            open: None,
            ahead: None,
            cancel: Arc::new(AtomicBool::new(false)),
            bytes_per_row: None,
            total_rows,
        })
    }

    fn path(&self, f: usize) -> PathBuf {
        let m = &self.manifest.files[f];
        self.dir.join(format!("{}-{}-{}", safe(&m.config), safe(&self.split), safe(&m.filename)))
    }

    fn cached(&self, f: usize) -> bool {
        std::fs::metadata(self.path(f))
            .is_ok_and(|m| m.len() == self.manifest.files[f].size || self.manifest.files[f].size == 0)
    }

    /// File `f` on disk: from the cache, from the background download, or downloaded now.
    fn ensure(&mut self, f: usize, stop: &AtomicBool) -> Res<()> {
        if let Some(a) = self.ahead.take_if(|a| a.file == f) {
            while !a.handle.is_finished() {
                if stop.load(Ordering::Acquire) {
                    self.ahead = Some(a);
                    return Err("Stopped".into());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            a.handle.join().map_err(|_| "A download thread failed".to_string())??;
        }
        if !self.cached(f) {
            let job = self.download_job(f);
            let cancel = Arc::clone(&self.cancel);
            let stop_now = || stop.load(Ordering::Acquire);
            job.run(&cancel, &stop_now)?;
        }
        self.after_download(f);
        Ok(())
    }

    fn download_job(&self, f: usize) -> Download {
        Download {
            progress: Arc::clone(&self.progress),
            agent: self.agent.clone(),
            name: self.name.clone(),
            url: self.manifest.files[f].url.clone(),
            size: self.manifest.files[f].size,
            path: self.path(f),
            file: f,
            files: self.manifest.files.len(),
        }
    }

    /// Starts downloading the file after `f` in the background, unless it is cached or already
    /// on its way.
    fn read_ahead(&mut self, f: usize) {
        let next = f + 1;
        if next >= self.manifest.files.len()
            || self.cached(next)
            || self.ahead.as_ref().is_some_and(|a| a.file == next)
        {
            return;
        }
        if self.ahead.as_ref().is_some_and(|a| !a.handle.is_finished()) {
            return;
        }
        let job = self.download_job(next);
        let cancel = Arc::clone(&self.cancel);
        let handle = std::thread::spawn(move || job.run(&cancel, &|| false));
        self.ahead = Some(Ahead { file: next, handle });
    }

    /// Counts a newly downloaded file's rows and keeps the cache within its limit.
    fn after_download(&mut self, f: usize) {
        if self.manifest.files[f].rows.is_none() {
            if let Ok(n) = file_rows(&self.path(f)) {
                self.manifest.files[f].rows = Some(n);
                write_manifest(&self.dir, &self.manifest);
            }
        }
        let keep = [self.path(f), self.path((f + 1).min(self.manifest.files.len() - 1))];
        evict(&self.root, self.limit, &keep);
    }

    /// Rows of file `f` (downloading it when they are not known yet).
    fn rows_of(&mut self, f: usize, stop: &AtomicBool) -> Res<u64> {
        if let Some(n) = self.manifest.files[f].rows {
            return Ok(n);
        }
        self.ensure(f, stop)?;
        self.manifest.files[f].rows.ok_or_else(|| format!("{}: a downloaded file cannot be read", self.name))
    }

    /// Opens file `f` at row `at` (reusing the open file when reading goes on where it was).
    fn open_at(&mut self, f: usize, at: u64, stop: &AtomicBool) -> Res<()> {
        if self.open.as_ref().is_some_and(|o| o.file == f && o.next == at) {
            return Ok(());
        }
        self.ensure(f, stop)?;
        let path = self.path(f);
        let file = std::fs::File::open(&path).map_err(|e| e.to_string())?;
        // Used now: the last file the cache would delete.
        let _ = file.set_modified(std::time::SystemTime::now());
        let reader =
            SerializedFileReader::new(file).map_err(|e| format!("Not a readable Parquet file: {e}"))?;
        let mut rows = RowIter::from_file_into(Box::new(reader));
        for _ in 0..at {
            if rows.next().is_none() {
                break;
            }
        }
        self.open = Some(Open { file: f, next: at, rows });
        self.read_ahead(f);
        Ok(())
    }

    /// The documents of `n` rows from row `at` of file `f` on (going on into the next files).
    fn read_rows(&mut self, mut f: usize, mut at: u64, n: u64, stop: &AtomicBool) -> Res<Vec<String>> {
        let mut docs = Vec::new();
        let mut filter = crate::filter::ConversationFilter::with(crate::filter::FilterChoice {
            duplicates: false,
            ..Default::default()
        });
        let mut left = n;
        while left > 0 && f < self.manifest.files.len() {
            self.open_at(f, at, stop)?;
            let o = self.open.as_mut().expect("opened");
            let mut ended = false;
            while left > 0 {
                let Some(row) = o.rows.next() else {
                    ended = true;
                    break;
                };
                let row = row
                    .map_err(|e| format!("A row of the Parquet file cannot be read: {e}"))?
                    .to_json_value();
                o.next += 1;
                left -= 1;
                if self.screen.is_some_and(|s| s(&row).is_some()) {
                    continue;
                }
                for d in (self.convert)(&row) {
                    if self.category != Category::Conversation || filter.keep(&d) {
                        docs.push(d);
                    }
                }
            }
            if ended || left > 0 {
                self.open = None;
                (f, at) = (f + 1, 0);
            }
        }
        Ok(docs)
    }
}

/// One file to download (on the reading's thread or in the background).
struct Download {
    progress: OnProgress,
    agent: ureq::Agent,
    name: String,
    url: String,
    size: u64,
    path: PathBuf,
    file: usize,
    files: usize,
}

impl Download {
    /// Downloads to a `.part` file, renamed when complete (an interrupted download continues).
    fn run(&self, cancel: &AtomicBool, stop: &dyn Fn() -> bool) -> Res<()> {
        let part = self.path.with_extension("part");
        let mut last = Instant::now();
        let mut progress = |received: u64| {
            if last.elapsed() >= Duration::from_millis(700) {
                last = Instant::now();
                (self.progress)(StreamProgress {
                    name: self.name.clone(),
                    file: self.file + 1,
                    files: self.files,
                    received,
                    size: self.size,
                });
            }
        };
        download_to(&self.agent, &self.url, &part, self.size, cancel, stop, &mut progress)
            .map_err(|e| format!("{}: {e}", self.name))?;
        std::fs::rename(&part, &self.path).map_err(|e| e.to_string())?;
        (self.progress)(StreamProgress {
            name: self.name.clone(),
            file: self.file + 1,
            files: self.files,
            received: self.size,
            size: self.size,
        });
        Ok(())
    }
}

impl ChunkSource for HfStream {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn chunk(&mut self, index: u64, stop: &AtomicBool) -> Result<Option<Vec<String>>, String> {
        let start = index * self.rows_per_chunk;
        let mut offset = 0;
        for f in 0..self.manifest.files.len() {
            let rows = self.rows_of(f, stop)?;
            if start < offset + rows {
                let docs = self.read_rows(f, start - offset, self.rows_per_chunk, stop)?;
                if index == 0 && self.bytes_per_row.is_none() {
                    let bytes: usize = docs.iter().map(|d| d.len() + 2).sum();
                    self.bytes_per_row = Some(bytes as f64 / self.rows_per_chunk.min(rows) as f64);
                }
                return Ok(Some(docs));
            }
            offset += rows;
        }
        Ok(None)
    }

    fn total_bytes(&self) -> Option<u64> {
        let rows = self.total_rows.or_else(|| self.manifest.files.iter().map(|f| f.rows).sum())?;
        Some((rows as f64 * self.bytes_per_row?) as u64)
    }
}

/// A corpus on this device read in a streamed reading (with streamed datasets, or read once).
pub(crate) struct StoredChunks {
    pub id: String,
    pub docs: Vec<String>,
}

impl ChunkSource for StoredChunks {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn chunk(&mut self, index: u64, _stop: &AtomicBool) -> Result<Option<Vec<String>>, String> {
        const PER: usize = 2000;
        let from = index as usize * PER;
        Ok((from < self.docs.len()).then(|| self.docs[from..(from + PER).min(self.docs.len())].to_vec()))
    }
    fn total_bytes(&self) -> Option<u64> {
        Some(self.docs.iter().map(|d| d.len() as u64 + 2).sum())
    }
}

fn read_manifest(dir: &Path) -> Manifest {
    std::fs::read(dir.join("manifest.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn write_manifest(dir: &Path, m: &Manifest) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(bytes) = serde_json::to_vec_pretty(m) {
        let _ = write_atomic(&dir.join("manifest.json"), &bytes);
    }
}

fn file_rows(path: &Path) -> Res<u64> {
    let r = SerializedFileReader::new(std::fs::File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| format!("Not a readable Parquet file: {e}"))?;
    Ok(r.metadata().file_metadata().num_rows().max(0) as u64)
}

/// The cached files (every dataset's), oldest use first, with their sizes.
fn cached_files(root: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
    let mut out = Vec::new();
    for d in std::fs::read_dir(root).into_iter().flatten().flatten() {
        for f in std::fs::read_dir(d.path()).into_iter().flatten().flatten() {
            let p = f.path();
            if p.file_name().is_some_and(|n| n == "manifest.json") {
                continue;
            }
            if let Ok(m) = f.metadata() {
                out.push((p, m.len(), m.modified().unwrap_or(std::time::UNIX_EPOCH)));
            }
        }
    }
    out.sort_by_key(|(_, _, t)| *t);
    out
}

/// Deletes the files used longest ago until the cache is within `limit` (never those in `keep`).
fn evict(root: &Path, limit: u64, keep: &[PathBuf]) {
    let files = cached_files(root);
    let mut total: u64 = files.iter().map(|(_, n, _)| n).sum();
    for (p, n, _) in files {
        if total <= limit {
            break;
        }
        if keep.contains(&p) {
            continue;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= n;
        }
    }
}

/// The cache as Global Settings shows it.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheInfo {
    bytes: u64,
    limit_gb: u64,
}

#[tauri::command]
pub fn stream_cache(app: AppHandle) -> Res<CacheInfo> {
    let bytes = cached_files(&streams_dir(&app)?).iter().map(|(_, n, _)| n).sum();
    Ok(CacheInfo { bytes, limit_gb: cache_gb(&app) })
}

#[tauri::command]
pub fn set_stream_cache_gb(app: AppHandle, gb: u64) -> Res<CacheInfo> {
    if !(1..=10_000).contains(&gb) {
        return Err("Choose 1 to 10,000 GB".into());
    }
    write_setting(&app, "streamCacheGb", gb.into())?;
    evict(&streams_dir(&app)?, gb << 30, &[]);
    stream_cache(app)
}

/// Deletes every cached file (refused while a reading runs: it may be reading them).
#[tauri::command]
pub fn clear_stream_cache(app: AppHandle, studio: State<Studio>) -> Res<CacheInfo> {
    not_teaching(&studio)?;
    let root = streams_dir(&app)?;
    for (p, ..) in cached_files(&root) {
        let _ = std::fs::remove_file(p);
    }
    stream_cache(app)
}

/// The datasets that can be streamed while reading.
#[tauri::command]
pub fn stream_sources() -> Vec<Source> {
    crate::sources::sources().into_iter().filter(streamable).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("yendory-streams-{tag}-{nanos:x}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_cache_deletes_the_files_used_longest_ago_down_to_its_limit() {
        let root = temp("evict");
        let a = root.join("a");
        std::fs::create_dir_all(&a).unwrap();
        let now = SystemTime::now();
        for (i, name) in ["old", "middle", "new", "reading"].iter().enumerate() {
            let p = a.join(name);
            std::fs::write(&p, vec![0u8; 100]).unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(now - Duration::from_secs(1000 - 100 * i as u64)).unwrap();
        }
        std::fs::write(a.join("manifest.json"), b"{}").unwrap();
        // "reading" is the oldest after this, but it is being read.
        let reading = a.join("reading");
        std::fs::File::options()
            .write(true)
            .open(&reading)
            .unwrap()
            .set_modified(now - Duration::from_secs(5000))
            .unwrap();
        evict(&root, 250, std::slice::from_ref(&reading));
        let left: Vec<String> = cached_files(&root)
            .iter()
            .map(|(p, ..)| p.file_name().unwrap().to_string_lossy().into())
            .collect();
        assert_eq!(left, ["reading", "new"]);
        assert!(a.join("manifest.json").exists(), "the manifest is never deleted");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn stored_corpora_come_in_chunks_with_their_size() {
        let docs: Vec<String> = (0..4500).map(|i| format!("Document {i}.")).collect();
        let mut s = StoredChunks { id: "x".into(), docs: docs.clone() };
        let never = AtomicBool::new(false);
        assert_eq!(s.chunk(0, &never).unwrap().unwrap().len(), 2000);
        assert_eq!(s.chunk(2, &never).unwrap().unwrap(), docs[4000..].to_vec());
        assert_eq!(s.chunk(3, &never).unwrap(), None);
        assert_eq!(s.total_bytes(), Some(docs.iter().map(|d| d.len() as u64 + 2).sum()));
    }

    #[test]
    fn every_hugging_face_source_can_be_streamed() {
        let all = crate::sources::sources();
        let streams = stream_sources();
        assert!(
            streams.iter().any(|s| s.id == "fineweb-edu") && streams.iter().any(|s| s.id == "wikipedia-en")
        );
        assert!(streams.iter().all(|s| matches!(s.fetch, Fetch::HfRows { .. } | Fetch::HfFirst { .. })));
        assert!(!streams.iter().any(|s| s.id == "babi"), "bAbI has no Parquet files");
        assert_eq!(streams.len(), all.iter().filter(|s| streamable(s)).count());
    }

    /// Live: streams Synthetic-Persona-Chat from Hugging Face: chunks in order, the same chunk again from the cache
    /// in a new stream (as a resumed reading reads it), the end, and a size estimate. Run with
    /// `cargo test -- --ignored streams_a_dataset`.
    #[test]
    #[ignore]
    fn streams_a_dataset_from_hugging_face() {
        let src = crate::sources::sources().into_iter().find(|s| s.id == "persona-chat").unwrap();
        let root = temp("live");
        let seen = Arc::new(Mutex::new(0usize));
        let s2 = Arc::clone(&seen);
        let progress: OnProgress = Arc::new(move |_| *s2.lock().unwrap() += 1);
        let never = AtomicBool::new(false);
        let mut a = HfStream::with(&src, root.clone(), 10 << 30, progress.clone()).unwrap();
        let first = a.chunk(0, &never).unwrap().unwrap();
        let second = a.chunk(1, &never).unwrap().unwrap();
        assert!(!first.is_empty() && !second.is_empty() && first != second);
        assert!(*seen.lock().unwrap() > 0, "download progress was reported");
        let total = a.total_bytes().unwrap();
        assert!(total > 1_000_000, "{total}");
        assert!(
            first.iter().all(|d| d.contains("U: ") && d.contains("N: ")),
            "conversations, as reading reads them"
        );
        // A new stream reads chunk 1 from the cache: the same documents.
        let mut b = HfStream::with(&src, root.clone(), 10 << 30, progress).unwrap();
        assert_eq!(b.chunk(1, &never).unwrap().unwrap(), second);
        // Past the last row: the end.
        let rows: u64 = b.manifest.files.iter().map(|f| f.rows.unwrap_or(0)).sum();
        assert!(rows > 0);
        assert_eq!(b.chunk(rows / b.rows_per_chunk + 1, &never).unwrap(), None);
        let _ = std::fs::remove_dir_all(root);
    }

    /// Live: a small model reads Synthetic-Persona-Chat while it streams (the Engine's streamed
    /// reading with this stream): it trains, checks, keeps a better checkpoint. Run with
    /// `cargo test -- --ignored reads_a_streamed`.
    #[test]
    #[ignore]
    fn reads_a_streamed_dataset() {
        use yendory_engine::learn::corpus::{PretrainConfig, PretrainEvent};
        use yendory_engine::learn::stream::{pretrain_stream_with, StreamPart};
        let src = crate::sources::sources().into_iter().find(|s| s.id == "persona-chat").unwrap();
        let root = temp("read");
        let stream = HfStream::with(&src, root.clone(), 10 << 30, Arc::new(|_| {})).unwrap();
        let c = yendory_engine::Config {
            d: 32,
            heads: 2,
            ff: 48,
            blocks: 2,
            split: 1,
            r1: 24,
            r2: 16,
            max_tokens: 64,
            ..Default::default()
        };
        let model = Bicameral::with_config(c, 3);
        let cfg = PretrainConfig {
            tokens: 60_000,
            batch_size: 8,
            window: 64,
            evaluations: 4,
            eval_windows: 16,
            ..Default::default()
        };
        let mut batches = 0;
        let r = pretrain_stream_with(
            &model,
            vec![StreamPart {
                name: src.name.into(),
                category: src.category,
                share: 1.,
                stage: None,
                source: Box::new(stream),
            }],
            &cfg,
            &mut |e| {
                if matches!(e, PretrainEvent::Batch { .. }) {
                    batches += 1;
                }
            },
            &mut |_| Ok(()),
            &AtomicBool::new(false),
            &mut yendory_engine::learn::recovery::Recovery::none(),
        )
        .unwrap();
        assert!(
            batches > 100 && r.accepted && r.best_loss < r.baseline_loss,
            "{batches} {} {}",
            r.baseline_loss,
            r.best_loss
        );
        println!(
            "streamed: {} tokens, loss {:.3} -> {:.3}, {} new words",
            r.tokens, r.baseline_loss, r.best_loss, r.new_words
        );
        let _ = std::fs::remove_dir_all(root);
    }
}
