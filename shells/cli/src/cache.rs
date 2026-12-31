//! The tuning cache as a file, and where that file lives. The tuner itself is
//! `megamath::tune`; this is the shell's side of its `Cache` seam (files and environment).

use megamath::tune::{Cache, parse_value_shape};
use std::path::{Path, PathBuf};

/// A [`Cache`] in one text file of `key|value` lines. Several processes can share it (see
/// [`write_cache`]).
#[derive(Clone, Debug)]
pub struct FileCache {
    path: PathBuf,
}

impl FileCache {
    /// A cache stored in the file at `path` (created on the first store).
    pub fn new(path: impl Into<PathBuf>) -> FileCache {
        FileCache { path: path.into() }
    }

    /// The file this cache reads and writes.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Cache for FileCache {
    /// The value of the first line that starts with `key|` and holds a tuning result, else of the first
    /// line that starts with `key|`; a missing or unreadable file is a miss. `store` leaves one line a
    /// key, but a file edited or merged by hand can have several, and a damaged one must not hide a
    /// good one after it.
    fn lookup(&self, key: &str) -> Option<String> {
        let prefix = format!("{key}|");
        let lines = read_cache(&self.path);
        let mut values = lines.iter().filter_map(|l| l.strip_prefix(&prefix));
        let first = values.clone().next();
        values
            .find(|v| parse_value_shape(v).is_some())
            .or(first)
            .map(str::to_string)
    }

    fn store(&self, key: &str, value: &str) {
        write_cache(&self.path, key, value);
    }
}

fn read_cache(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .map(|s| s.lines().map(str::to_string).collect())
        .unwrap_or_default()
}

/// Replaces (or adds) the entry for `key` in the cache file at `path`, creating missing parent
/// directories. The file is written to `<path>.tmp.<pid>` and renamed over `path`, so concurrent
/// readers never see a partial file and several processes can share one cache. (Two processes
/// writing at the same moment can each drop the other's new entry, which only costs a retune.)
/// Failures are reported on stderr and otherwise ignored: the cache is an optimisation.
pub fn write_cache(path: &Path, key: &str, value: &str) {
    let prefix = format!("{key}|");
    let mut lines: Vec<String> = read_cache(path)
        .into_iter()
        .filter(|l| !l.starts_with(&prefix))
        .collect();
    lines.push(format!("{prefix}{value}"));
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp.{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&tmp, lines.join("\n") + "\n")?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("cannot write tuning cache {}: {e}", path.display());
    }
}

/// The environment values that decide where the tuning cache lives (injectable for tests).
#[derive(Clone, Debug, Default)]
pub struct CacheEnv {
    /// `MEGAMATH_CACHE`: the cache file itself.
    pub megamath_cache: Option<PathBuf>,
    /// `LOCALAPPDATA` (Windows).
    pub local_app_data: Option<PathBuf>,
    /// `XDG_CACHE_HOME`.
    pub xdg_cache_home: Option<PathBuf>,
    /// `HOME`.
    pub home: Option<PathBuf>,
}

impl CacheEnv {
    /// The values of the real process environment.
    pub fn from_process() -> CacheEnv {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        CacheEnv {
            megamath_cache: var("MEGAMATH_CACHE"),
            local_app_data: var("LOCALAPPDATA"),
            xdg_cache_home: var("XDG_CACHE_HOME"),
            home: var("HOME"),
        }
    }
}

/// The per-user default cache file, or `None` when no cache directory can be determined (the
/// engine then runs without a cache). `MEGAMATH_CACHE` wins; otherwise Windows uses
/// `%LOCALAPPDATA%\megamath\tune.cache` and other systems `$XDG_CACHE_HOME/megamath/tune.cache` or
/// `$HOME/.cache/megamath/tune.cache`. Empty variables count as unset.
pub fn default_cache_path(env: &CacheEnv, windows: bool) -> Option<PathBuf> {
    let set = |p: &Option<PathBuf>| p.clone().filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = set(&env.megamath_cache) {
        return Some(p);
    }
    let dir = if windows {
        set(&env.local_app_data)?
    } else {
        set(&env.xdg_cache_home).or_else(|| set(&env.home).map(|h| h.join(".cache")))?
    };
    Some(dir.join("megamath").join("tune.cache"))
}

/// The cache file to use: none with `--no-cache`, else `--cache PATH`, else the default.
pub fn resolve_cache(
    explicit: Option<PathBuf>,
    disabled: bool,
    env: &CacheEnv,
    windows: bool,
) -> Option<PathBuf> {
    if disabled {
        None
    } else {
        explicit.or_else(|| default_cache_path(env, windows))
    }
}
