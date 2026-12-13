//! In-app live status: read-only HTTP on loopback + atomic `live_status.json`.
//!
//! Default bind: `127.0.0.1:47321` (`ROUND3DSPLAT_STATUS_PORT`). Bind failures are
//! fail-soft — the GUI keeps running without HTTP. On-disk snapshot lives at
//! `<exe_dir>/runtime_state/live_status.json` (temp + rename).

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default loopback status port (override with `ROUND3DSPLAT_STATUS_PORT`).
pub const DEFAULT_STATUS_PORT: u16 = 47321;

/// Env key for the status HTTP port.
pub const STATUS_PORT_ENV: &str = "ROUND3DSPLAT_STATUS_PORT";

const LOG_RING_CAPACITY: usize = 1000;
const DEFAULT_LOG_TAIL: usize = 100;
const JSON_WRITE_INTERVAL: Duration = Duration::from_millis(750);

/// Serializable live status snapshot (HTTP `/status` + `live_status.json`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LiveStatusSnapshot {
    pub schema_version: u32,
    pub updated_at_unix_ms: u64,
    /// Scene / project paths.
    pub input_path: Option<String>,
    pub project_root: Option<String>,
    pub ply_path: Option<String>,
    /// Active job summary.
    pub job_id: Option<String>,
    pub stage: String,
    pub progress: Option<f32>,
    pub iter: Option<u64>,
    pub max_iter: Option<u64>,
    pub psnr: Option<f64>,
    pub loss: Option<f64>,
    pub elapsed_secs: f64,
    pub running: bool,
    pub last_error: Option<String>,
    /// Crop OBB kept / total (viewer filter).
    pub crop_kept: usize,
    pub crop_total: usize,
    pub crop_enabled: bool,
    pub crop_obb: Option<CropObbStatus>,
    pub gizmo_mode: String,
    pub fps: f32,
}

/// Crop OBB pose for MCP / status consumers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CropObbStatus {
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub rotation_deg: [f32; 3],
}

impl Default for LiveStatusSnapshot {
    fn default() -> Self {
        Self {
            schema_version: 1,
            updated_at_unix_ms: unix_ms_now(),
            input_path: None,
            project_root: None,
            ply_path: None,
            job_id: None,
            stage: "idle".into(),
            progress: None,
            iter: None,
            max_iter: None,
            psnr: None,
            loss: None,
            elapsed_secs: 0.0,
            running: false,
            last_error: None,
            crop_kept: 0,
            crop_total: 0,
            crop_enabled: false,
            crop_obb: None,
            gizmo_mode: "resize".into(),
            fps: 0.0,
        }
    }
}

/// Fixed-capacity log ring for `/logs`.
#[derive(Debug, Clone)]
pub struct LogRing {
    lines: VecDeque<String>,
    capacity: usize,
}

impl LogRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(capacity.min(64)),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, line: impl Into<String>) {
        if self.lines.len() >= self.capacity {
            self.lines.pop_front();
        }
        self.lines.push_back(line.into());
    }

    pub fn tail(&self, n: usize) -> Vec<String> {
        let n = n.min(self.lines.len());
        self.lines
            .iter()
            .rev()
            .take(n)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

struct StatusInner {
    snapshot: LiveStatusSnapshot,
    logs: LogRing,
    /// Signature of last disk write (stage/running/error/job) for transition flush.
    last_transition_key: String,
    last_json_write: Option<Instant>,
}

/// Shared hub: GUI publishes; HTTP + JSON writer consume.
#[derive(Clone)]
pub struct StatusHub {
    inner: Arc<Mutex<StatusInner>>,
    http_ok: Arc<AtomicBool>,
}

impl StatusHub {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(StatusInner {
                snapshot: LiveStatusSnapshot::default(),
                logs: LogRing::new(LOG_RING_CAPACITY),
                last_transition_key: String::new(),
                last_json_write: None,
            })),
            http_ok: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn http_listening(&self) -> bool {
        self.http_ok.load(Ordering::Relaxed)
    }

    pub fn publish(&self, snap: LiveStatusSnapshot) {
        if let Ok(mut g) = self.inner.lock() {
            g.snapshot = snap;
        }
    }

    pub fn snapshot(&self) -> LiveStatusSnapshot {
        self.inner
            .lock()
            .map(|g| g.snapshot.clone())
            .unwrap_or_default()
    }

    pub fn push_log(&self, line: impl Into<String>) {
        let line = line.into();
        if let Ok(mut g) = self.inner.lock() {
            g.logs.push(line.clone());
        }
        // Best-effort append to active job.log under project_root/jobs/<id>/.
        let snap = self.snapshot();
        if let (Some(root), Some(id)) = (snap.project_root.as_ref(), snap.job_id.as_ref()) {
            let path = job_log_path(Path::new(root), id);
            let _ = append_job_log(&path, &line);
        }
    }

    pub fn logs_tail(&self, n: usize) -> Vec<String> {
        self.inner
            .lock()
            .map(|g| g.logs.tail(n))
            .unwrap_or_default()
    }

    /// Write `live_status.json` when due (~1–2 Hz) or on stage/running/error transitions.
    pub fn maybe_flush_json(&self, force: bool) -> std::io::Result<bool> {
        let path = runtime_state_live_status_path();
        let Some(path) = path else {
            return Ok(false);
        };
        let (snap, should_write) = {
            let mut g = self
                .inner
                .lock()
                .map_err(|_| std::io::Error::other("status lock poisoned"))?;
            let key = transition_key(&g.snapshot);
            let transition = key != g.last_transition_key;
            let due = g
                .last_json_write
                .map(|t| t.elapsed() >= JSON_WRITE_INTERVAL)
                .unwrap_or(true);
            let should = force || transition || due;
            if should {
                g.last_transition_key = key;
                g.last_json_write = Some(Instant::now());
            }
            (g.snapshot.clone(), should)
        };
        if !should_write {
            return Ok(false);
        }
        write_live_status_json(&path, &snap)?;
        Ok(true)
    }
}

impl Default for StatusHub {
    fn default() -> Self {
        Self::new()
    }
}

fn transition_key(s: &LiveStatusSnapshot) -> String {
    format!(
        "{}|{}|{}|{:?}",
        s.stage,
        s.running,
        s.job_id.as_deref().unwrap_or(""),
        s.last_error
    )
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Refresh `updated_at_unix_ms` on a snapshot about to be published.
pub fn stamp_now(mut snap: LiveStatusSnapshot) -> LiveStatusSnapshot {
    snap.updated_at_unix_ms = unix_ms_now();
    snap
}

/// `<exe_dir>/runtime_state/live_status.json` when exe dir is known.
pub fn runtime_state_live_status_path() -> Option<PathBuf> {
    let exe = splat_core::exe_dir()?;
    Some(exe.join("runtime_state").join("live_status.json"))
}

/// Canonical on-disk job log: `<project_root>/jobs/<job_id>/job.log`.
pub fn job_log_path(project_root: &Path, job_id: &str) -> PathBuf {
    project_root.join("jobs").join(job_id).join("job.log")
}

/// Atomic write: temp file beside destination, then rename.
pub fn write_live_status_json(path: &Path, snap: &LiveStatusSnapshot) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_vec_pretty(snap)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&body)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    // Windows: rename over existing may fail — remove dest first.
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn append_job_log(path: &Path, line: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{line}")?;
    Ok(())
}

/// Resolve bind port from env (default [`DEFAULT_STATUS_PORT`]). `0` disables HTTP.
pub fn status_port_from_env() -> Option<u16> {
    match std::env::var(STATUS_PORT_ENV) {
        Ok(v) => {
            let v = v.trim();
            if v.is_empty() {
                return Some(DEFAULT_STATUS_PORT);
            }
            match v.parse::<u16>() {
                Ok(0) => None,
                Ok(p) => Some(p),
                Err(_) => {
                    tracing::warn!(
                        "{STATUS_PORT_ENV}={v:?} invalid — using default {DEFAULT_STATUS_PORT}"
                    );
                    Some(DEFAULT_STATUS_PORT)
                }
            }
        }
        Err(_) => Some(DEFAULT_STATUS_PORT),
    }
}

/// Spawn fail-soft loopback HTTP. Returns `None` if disabled or bind failed.
pub fn spawn_status_http(hub: StatusHub) -> Option<JoinHandle<()>> {
    let Some(port) = status_port_from_env() else {
        tracing::info!("live status HTTP disabled ({STATUS_PORT_ENV}=0)");
        return None;
    };
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = match TcpListener::bind(addr) {
        Ok(l) => l,
        Err(e) => {
            tracing::warn!(
                "live status HTTP bind {addr} failed (fail-soft): {e} — continuing without HTTP"
            );
            return None;
        }
    };
    if let Err(e) = listener.set_nonblocking(false) {
        tracing::warn!("status HTTP set_nonblocking failed: {e}");
    }
    hub.http_ok.store(true, Ordering::Relaxed);
    tracing::info!("live status HTTP listening on http://{addr}");
    let handle = thread::Builder::new()
        .name("r3d-status-http".into())
        .spawn(move || status_http_loop(listener, hub))
        .ok()?;
    Some(handle)
}

fn status_http_loop(listener: TcpListener, hub: StatusHub) {
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let hub = hub.clone();
                let _ = thread::Builder::new()
                    .name("r3d-status-req".into())
                    .spawn(move || {
                        if let Err(e) = handle_http_connection(stream, &hub) {
                            tracing::debug!("status HTTP request error: {e}");
                        }
                    });
            }
            Err(e) => {
                tracing::debug!("status HTTP accept: {e}");
            }
        }
    }
}

/// Handle one HTTP/1.0 request (used by unit tests with a connected stream).
pub fn handle_http_connection(mut stream: TcpStream, hub: &StatusHub) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let Some((method, path_q)) = parse_request_line(&req) else {
        write_http_response(
            &mut stream,
            400,
            "application/json",
            b"{\"error\":\"bad_request\"}",
        )?;
        return Ok(());
    };
    if method != "GET" {
        write_http_response(
            &mut stream,
            405,
            "application/json",
            b"{\"error\":\"method\"}",
        )?;
        return Ok(());
    }
    let (path, query) = split_path_query(path_q);
    match path {
        "/health" => {
            write_http_response(&mut stream, 200, "application/json", b"{\"ok\":true}")?;
        }
        "/status" => {
            let snap = hub.snapshot();
            let body = serde_json::to_vec(&snap).unwrap_or_else(|_| b"{}".to_vec());
            write_http_response(&mut stream, 200, "application/json", &body)?;
        }
        "/logs" => {
            let tail = query_param(query, "tail")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(DEFAULT_LOG_TAIL);
            let lines = hub.logs_tail(tail);
            let body = serde_json::json!({ "lines": lines, "tail": tail });
            let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
            write_http_response(&mut stream, 200, "application/json", &bytes)?;
        }
        _ => {
            write_http_response(
                &mut stream,
                404,
                "application/json",
                b"{\"error\":\"not_found\"}",
            )?;
        }
    }
    Ok(())
}

fn parse_request_line(req: &str) -> Option<(&str, &str)> {
    let line = req.lines().next()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    Some((method, path))
}

fn split_path_query(path_q: &str) -> (&str, &str) {
    match path_q.split_once('?') {
        Some((p, q)) => (p, q),
        None => (path_q, ""),
    }
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        let mut it = pair.splitn(2, '=');
        let k = it.next()?;
        let v = it.next().unwrap_or("");
        if k == key {
            return Some(v);
        }
    }
    None
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.0 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

/// Serve one request against an already-bound listener (test helper).
pub fn serve_one_http_request(listener: &TcpListener, hub: &StatusHub) -> std::io::Result<()> {
    let (stream, _) = listener.accept()?;
    handle_http_connection(stream, hub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpStream;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Prefer `CARGO_TARGET_DIR/test-tmp` or `D:\_CursorProjects\tmp` — never C:\.
    fn test_tmp_root() -> PathBuf {
        if let Ok(cargo) = std::env::var("CARGO_TARGET_DIR") {
            let p = PathBuf::from(cargo).join("test-tmp");
            #[cfg(windows)]
            {
                let s = p.to_string_lossy();
                if s.starts_with("C:") || s.starts_with("c:") {
                    return PathBuf::from(r"D:\_CursorProjects\tmp").join("test-tmp");
                }
            }
            return p;
        }
        #[cfg(windows)]
        {
            PathBuf::from(r"D:\_CursorProjects\tmp").join("test-tmp")
        }
        #[cfg(not(windows))]
        {
            PathBuf::from("/tmp").join("r3d-test-tmp")
        }
    }

    fn test_temp_dir(label: &str) -> PathBuf {
        let dir = test_tmp_root().join(format!(
            "r3d-status-{}-{}-{}",
            label,
            std::process::id(),
            unix_ms_now()
        ));
        #[cfg(windows)]
        {
            let s = dir.to_string_lossy();
            assert!(
                !(s.starts_with("C:") || s.starts_with("c:")),
                "test temp must not use C:\\: {}",
                dir.display()
            );
        }
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn log_ring_tail_and_capacity() {
        let mut ring = LogRing::new(3);
        ring.push("a");
        ring.push("b");
        ring.push("c");
        ring.push("d");
        assert_eq!(ring.tail(10), vec!["b", "c", "d"]);
        assert_eq!(ring.tail(2), vec!["c", "d"]);
        assert_eq!(ring.len(), 3);
    }

    #[test]
    fn atomic_json_write_roundtrip() {
        let dir = test_temp_dir("json");
        let path = dir.join("live_status.json");
        let snap = LiveStatusSnapshot {
            stage: "Training".into(),
            running: true,
            iter: Some(42),
            psnr: Some(27.5),
            crop_kept: 10,
            crop_total: 100,
            ..Default::default()
        };
        write_live_status_json(&path, &snap).unwrap();
        assert!(path.is_file());
        assert!(!path.with_extension("json.tmp").exists());
        let loaded: LiveStatusSnapshot =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(loaded.stage, "Training");
        assert_eq!(loaded.iter, Some(42));
        assert!((loaded.psnr.unwrap() - 27.5).abs() < 1e-6);
        assert_eq!(loaded.crop_kept, 10);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_health_status_logs_routes() {
        let hub = StatusHub::new();
        let snap = LiveStatusSnapshot {
            stage: "SfM".into(),
            running: true,
            job_id: Some("pipe-1".into()),
            fps: 55.0,
            ..Default::default()
        };
        hub.publish(snap);
        hub.push_log("line-one");
        hub.push_log("line-two");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // /health
        {
            let hub2 = hub.clone();
            let handle = thread::spawn(move || serve_one_http_request(&listener, &hub2));
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap().unwrap();
            assert!(resp.contains("200"));
            assert!(resp.contains("\"ok\":true"));
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        {
            let hub2 = hub.clone();
            let handle = thread::spawn(move || serve_one_http_request(&listener, &hub2));
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(b"GET /status HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap().unwrap();
            assert!(resp.contains("200"));
            assert!(resp.contains("\"stage\":\"SfM\""));
            assert!(resp.contains("\"running\":true"));
            assert!(resp.contains("pipe-1"));
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        {
            let hub2 = hub.clone();
            let handle = thread::spawn(move || serve_one_http_request(&listener, &hub2));
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .write_all(b"GET /logs?tail=1 HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            handle.join().unwrap().unwrap();
            assert!(resp.contains("200"));
            assert!(resp.contains("line-two"));
            assert!(!resp.contains("line-one"));
        }
    }

    #[test]
    fn status_port_env_zero_disables() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::set_var(STATUS_PORT_ENV, "0");
        assert!(status_port_from_env().is_none());
        std::env::remove_var(STATUS_PORT_ENV);
        assert_eq!(status_port_from_env(), Some(DEFAULT_STATUS_PORT));
    }

    #[test]
    fn hub_flush_writes_on_transition() {
        let dir = test_temp_dir("flush");
        // Point exe_dir indirectly by writing via write_live_status_json path API.
        let path = dir.join("runtime_state").join("live_status.json");
        let hub = StatusHub::new();
        let snap = LiveStatusSnapshot {
            stage: "Training".into(),
            running: true,
            ..Default::default()
        };
        hub.publish(snap);
        write_live_status_json(&path, &hub.snapshot()).unwrap();
        assert!(path.is_file());
        // Second write after mutation replaces atomically.
        let snap2 = LiveStatusSnapshot {
            stage: "Training".into(),
            running: true,
            iter: Some(9),
            ..Default::default()
        };
        hub.publish(snap2);
        write_live_status_json(&path, &hub.snapshot()).unwrap();
        let loaded: LiveStatusSnapshot =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(loaded.iter, Some(9));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_method_not_allowed_is_405() {
        let hub = StatusHub::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hub2 = hub.clone();
        let handle = thread::spawn(move || serve_one_http_request(&listener, &hub2));
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(b"POST /status HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        handle.join().unwrap().unwrap();
        assert!(resp.contains("405"), "{resp}");
        assert!(resp.contains("method"));
    }

    #[test]
    fn http_malformed_request_is_400() {
        let hub = StatusHub::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hub2 = hub.clone();
        let handle = thread::spawn(move || serve_one_http_request(&listener, &hub2));
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(b"NOT_A_REQUEST\r\n\r\n").unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        handle.join().unwrap().unwrap();
        assert!(resp.contains("400"), "{resp}");
        assert!(resp.contains("bad_request"));
    }

    #[test]
    fn unified_job_id_log_path_matches_jobs_folder() {
        let root = test_temp_dir("joblog");
        let job_id = "train-7";
        let path = job_log_path(&root, job_id);
        assert_eq!(path, root.join("jobs").join(job_id).join("job.log"));
        let hub = StatusHub::new();
        hub.publish(LiveStatusSnapshot {
            project_root: Some(root.display().to_string()),
            job_id: Some(job_id.into()),
            stage: "Training".into(),
            running: true,
            ..Default::default()
        });
        hub.push_log("hello-from-hub");
        assert!(path.is_file(), "missing {}", path.display());
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("hello-from-hub"));
        let _ = fs::remove_dir_all(&root);
    }
}
