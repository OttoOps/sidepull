//! Shared pure-Rust fixture worker installation helpers for integration tests.

#![allow(dead_code)]

use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io,
    path::Path,
    sync::OnceLock,
};

pub fn fixture_worker_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_sidepull-fixture-worker"))
}

pub fn fixture_worker_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| {
        let mut file = File::open(fixture_worker_bin()).expect("open sidepull-fixture-worker");
        let mut hasher = Sha256::new();
        io::copy(&mut file, &mut hasher).expect("hash sidepull-fixture-worker");
        format!("{:x}", hasher.finalize())
    })
}

pub fn install_fixture_worker(dest: &Path) {
    let src = fixture_worker_bin();
    // Unlink any previous link/copy at `dest` first so reinstalling into a
    // reused fixture directory never overwrites a hard-linked running binary
    // (which fails with ETXTBSY or would clobber the source executable).
    let _ = fs::remove_file(dest);
    if fs::hard_link(src, dest).is_err() {
        fs::copy(src, dest).expect("copy sidepull-fixture-worker");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dest, fs::Permissions::from_mode(0o700))
                .expect("chmod copied fixture worker");
        }
    }
}

#[cfg(feature = "server")]
pub mod http {
    use axum::{
        Router,
        body::Bytes,
        http::{HeaderMap, Method, Request as HttpRequest, header},
    };
    use http_body_util::{BodyExt, Full};
    use hyper::client::conn::http1;
    use hyper_util::rt::TokioIo;
    use serde_json::Value;
    use std::{
        net::SocketAddr,
        path::{Path, PathBuf},
        process::{Child, ExitStatus},
        time::{Duration, Instant},
    };
    use tokio::{
        io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
        net::TcpListener,
        task::JoinHandle,
    };

    /// RAII guard that always kills and reaps a spawned child process on drop
    /// (including panic unwinding) so tests never leak background servers.
    pub struct ChildGuard {
        child: Child,
    }

    impl ChildGuard {
        pub fn new(child: Child) -> Self {
            Self { child }
        }

        pub fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
            self.child.try_wait()
        }

        pub fn stop(mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// RAII guard that aborts an in-process Axum server task on drop.
    pub struct ServerGuard {
        addr: SocketAddr,
        handle: JoinHandle<()>,
    }

    impl ServerGuard {
        pub async fn spawn(app: Router) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind ephemeral 127.0.0.1:0");
            let addr = listener.local_addr().expect("listener local_addr");
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Self { addr, handle }
        }

        pub fn addr(&self) -> SocketAddr {
            self.addr
        }
    }

    impl Drop for ServerGuard {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    #[cfg(unix)]
    pub async fn wait_for_uds(sock: &Path, child: &mut ChildGuard) {
        let deadline = Instant::now() + Duration::from_secs(12);
        loop {
            if let Some(status) = child.try_wait().expect("poll child server") {
                panic!("server exited prematurely with {status} before socket appeared");
            }
            if sock.exists() && tokio::net::UnixStream::connect(sock).await.is_ok() {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for server unix socket {}",
                sock.display()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub struct HttpResponse {
        pub status: u16,
        pub headers: HeaderMap,
        pub body: Vec<u8>,
    }

    impl HttpResponse {
        pub fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap_or_else(|err| {
                panic!(
                    "expected JSON response (status {}), got error {err}: {}",
                    self.status,
                    self.text()
                )
            })
        }

        pub fn text(&self) -> String {
            String::from_utf8_lossy(&self.body).into_owned()
        }

        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers.get(name).and_then(|v| v.to_str().ok())
        }
    }

    /// Sends `rest` only once the server has started answering `start`, the way
    /// a slow upload meets an early refusal, and returns the whole answer.
    pub async fn finish_sending_after_answer(
        mut stream: impl AsyncRead + AsyncWrite + Unpin,
        start: &[u8],
        rest: &[u8],
    ) -> String {
        stream.write_all(start).await.expect("send the start");
        let mut answer = vec![0; 4096];
        let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut answer))
            .await
            .expect("the answer must not wait for the rest of the body")
            .expect("read the answer");
        answer.truncate(n);
        tokio::time::sleep(Duration::from_millis(100)).await;
        stream
            .write_all(rest)
            .await
            .expect("the server must let a refused client finish sending");
        tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut answer))
            .await
            .expect("the server must close once the client is done")
            .expect("read to end");
        String::from_utf8(answer).expect("UTF-8 answer")
    }

    enum Transport {
        #[cfg(unix)]
        Uds(PathBuf),
        Tcp(SocketAddr),
    }

    pub struct TestHttpClient {
        transport: Transport,
        track_cookies: bool,
        cookie: Option<String>,
    }

    impl TestHttpClient {
        #[cfg(unix)]
        pub fn uds(path: PathBuf) -> Self {
            Self {
                transport: Transport::Uds(path),
                track_cookies: false,
                cookie: None,
            }
        }

        pub fn tcp(addr: SocketAddr) -> Self {
            Self {
                transport: Transport::Tcp(addr),
                track_cookies: false,
                cookie: None,
            }
        }

        pub fn with_cookies(mut self) -> Self {
            self.track_cookies = true;
            self
        }

        pub async fn request(
            &mut self,
            method: Method,
            path: &str,
            body: Option<Vec<u8>>,
            content_type: Option<&str>,
            extra_headers: &[(&str, &str)],
        ) -> HttpResponse {
            let mut builder = HttpRequest::builder()
                .method(method)
                .uri(path)
                .header(header::HOST, "local");
            if let Some(ct) = content_type {
                builder = builder.header(header::CONTENT_TYPE, ct);
            }
            if self.track_cookies
                && let Some(ref c) = self.cookie
            {
                builder = builder.header(header::COOKIE, c.as_str());
            }
            for &(k, v) in extra_headers {
                builder = builder.header(k, v);
            }
            let payload = body.unwrap_or_default();
            let req = builder
                .body(Full::new(Bytes::from(payload)))
                .expect("build http request");

            let resp = match &self.transport {
                #[cfg(unix)]
                Transport::Uds(sock) => {
                    let stream =
                        tokio::net::UnixStream::connect(sock)
                            .await
                            .unwrap_or_else(|err| {
                                panic!("connect unix socket {}: {err}", sock.display())
                            });
                    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
                        .await
                        .expect("http1 uds handshake");
                    let driver = tokio::spawn(async move {
                        let _ = conn.await;
                    });
                    let res = sender.send_request(req).await.expect("send uds request");
                    let status = res.status().as_u16();
                    let headers = res.headers().clone();
                    let bytes = res
                        .into_body()
                        .collect()
                        .await
                        .expect("collect uds response body")
                        .to_bytes()
                        .to_vec();
                    driver.abort();
                    HttpResponse {
                        status,
                        headers,
                        body: bytes,
                    }
                }
                Transport::Tcp(addr) => {
                    let stream = tokio::net::TcpStream::connect(addr)
                        .await
                        .unwrap_or_else(|err| panic!("connect tcp {addr}: {err}"));
                    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
                        .await
                        .expect("http1 tcp handshake");
                    let driver = tokio::spawn(async move {
                        let _ = conn.await;
                    });
                    let res = sender.send_request(req).await.expect("send tcp request");
                    let status = res.status().as_u16();
                    let headers = res.headers().clone();
                    let bytes = res
                        .into_body()
                        .collect()
                        .await
                        .expect("collect tcp response body")
                        .to_bytes()
                        .to_vec();
                    driver.abort();
                    HttpResponse {
                        status,
                        headers,
                        body: bytes,
                    }
                }
            };

            if self.track_cookies
                && let Some(raw_cookie) = resp.header("set-cookie")
                && let Some(pair) = raw_cookie.split(';').next()
            {
                self.cookie = Some(pair.trim().to_owned());
            }
            resp
        }

        pub async fn get(&mut self, path: &str) -> HttpResponse {
            self.request(Method::GET, path, None, None, &[]).await
        }

        pub async fn delete(&mut self, path: &str) -> HttpResponse {
            self.request(Method::DELETE, path, None, None, &[]).await
        }

        pub async fn post_json(&mut self, path: &str, body: &Value) -> HttpResponse {
            let raw = serde_json::to_vec(body).expect("serialize JSON request");
            self.request(Method::POST, path, Some(raw), Some("application/json"), &[])
                .await
        }

        pub async fn post_raw(
            &mut self,
            path: &str,
            body: Vec<u8>,
            content_type: &str,
        ) -> HttpResponse {
            self.request(Method::POST, path, Some(body), Some(content_type), &[])
                .await
        }
    }
}
