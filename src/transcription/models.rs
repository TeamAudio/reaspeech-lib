use super::emit_stage;
use crate::common::WorkerContext;
use crate::config;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;
use std::time::Duration;

static NEXT_PARTIAL_ID: AtomicU64 = AtomicU64::new(0);

pub struct ModelBundle {
    pub config: PathBuf,
    pub generation_config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
    pub mel_filters_80: PathBuf,
    pub mel_filters_128: PathBuf,
}

pub fn ensure_model(
    job_id: &str,
    model_name: &str,
    models_dir: &Path,
    context: &WorkerContext,
) -> Result<ModelBundle, String> {
    if !config::WHISPER_MODELS.contains(&model_name) {
        return Err("Unknown Whisper model".into());
    }

    let directory = models_dir.join(format!("candle-whisper-{model_name}"));
    fs::create_dir_all(&directory)
        .map_err(|error| format!("Could not create model directory: {error}"))?;
    let fetch = |filename: &str, description: &str| {
        ensure_download(
            job_id,
            context,
            directory.join(filename),
            &config::whisper_model_url(model_name, filename),
            description,
        )
    };
    let config = fetch("config.json", "model configuration")?;
    let generation_config = fetch("generation_config.json", "generation configuration")?;
    let tokenizer = fetch("tokenizer.json", "tokenizer")?;
    let weights = fetch("model.safetensors", "model weights")?;
    let mel_filters_80 = ensure_download(
        job_id,
        context,
        directory.join("melfilters.bytes"),
        config::MEL_FILTERS_80_URL,
        "mel filters",
    )?;
    let mel_filters_128 = ensure_download(
        job_id,
        context,
        directory.join("melfilters128.bytes"),
        config::MEL_FILTERS_128_URL,
        "128-bin mel filters",
    )?;
    Ok(ModelBundle {
        config,
        generation_config,
        tokenizer,
        weights,
        mel_filters_80,
        mel_filters_128,
    })
}

#[cfg(feature = "vad")]
pub fn ensure_vad_model(
    job_id: &str,
    models_dir: &Path,
    context: &WorkerContext,
) -> Result<PathBuf, String> {
    ensure_download(
        job_id,
        context,
        models_dir.join(config::VAD_MODEL_FILENAME),
        config::VAD_MODEL_URL,
        "Silero VAD model",
    )
}

pub(super) fn models_directory(models_path: Option<&Path>) -> Result<PathBuf, String> {
    let models_dir = models_path
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("MODELS_PATH").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("models"));
    fs::create_dir_all(&models_dir)
        .map_err(|error| format!("Could not create model directory: {error}"))?;
    Ok(models_dir)
}

fn ensure_download(
    job_id: &str,
    context: &WorkerContext,
    destination: PathBuf,
    url: &str,
    description: &str,
) -> Result<PathBuf, String> {
    if context.cancellation.is_cancelled(job_id) {
        return Err("cancelled".into());
    }
    let progress_message = download_progress_message(description);
    if destination.is_file() {
        emit_stage(job_id, &progress_message, 100);
        return Ok(destination);
    }

    let _lock = lock_destination(&destination, job_id, context)?;
    if destination.is_file() {
        emit_stage(job_id, &progress_message, 100);
        return Ok(destination);
    }

    let (partial, output) = create_partial(&destination)?;
    let result = download_to_partial(job_id, context, url, description, output);
    if let Err(error) = result {
        let _ = fs::remove_file(&partial);
        return Err(error);
    }

    finish_download(&partial, &destination, job_id, context)?;
    emit_stage(job_id, &progress_message, 100);
    Ok(destination)
}

fn lock_destination(
    destination: &Path,
    job_id: &str,
    context: &WorkerContext,
) -> Result<File, String> {
    const LOCK_POLL_INTERVAL: Duration = Duration::from_millis(50);
    let mut lock_name = destination.as_os_str().to_os_string();
    lock_name.push(".lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(PathBuf::from(lock_name))
        .map_err(|error| format!("Could not open model download lock: {error}"))?;
    loop {
        if context.cancellation.is_cancelled(job_id) {
            return Err("cancelled".into());
        }
        match lock_file.try_lock() {
            Ok(()) => return Ok(lock_file),
            Err(TryLockError::WouldBlock) => {
                if context.cancellation.wait_timeout(job_id, LOCK_POLL_INTERVAL) {
                    return Err("cancelled".into());
                }
            }
            Err(TryLockError::Error(error)) => {
                return Err(format!("Could not lock model download: {error}"));
            }
        }
    }
}

fn create_partial(destination: &Path) -> Result<(PathBuf, File), String> {
    loop {
        let id = NEXT_PARTIAL_ID.fetch_add(1, Ordering::Relaxed);
        let partial = destination.with_extension(format!("part.{}.{}", std::process::id(), id));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)
        {
            Ok(file) => return Ok((partial, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("Could not create model file: {error}")),
        }
    }
}

fn finish_download(
    partial: &Path,
    destination: &Path,
    job_id: &str,
    context: &WorkerContext,
) -> Result<(), String> {
    if destination.is_file() {
        let _ = fs::remove_file(partial);
        return Ok(());
    }
    const RETRIES: usize = 30;
    for attempt in 0..=RETRIES {
        match fs::rename(partial, destination) {
            Ok(()) => return Ok(()),
            Err(error)
                if cfg!(windows)
                    && matches!(error.raw_os_error(), Some(32 | 33))
                    && attempt < RETRIES =>
            {
                if context
                    .cancellation
                    .wait_timeout(job_id, Duration::from_secs(1))
                {
                    let _ = fs::remove_file(partial);
                    return Err("cancelled".into());
                }
            }
            Err(error) => {
                return Err(format!(
                    "Could not finish model download: {error}. The completed download remains at {}",
                    partial.display()
                ));
            }
        }
    }
    unreachable!("the final rename attempt always returns")
}

async fn run_cancellable<T, F>(
    job_id: &str,
    context: &WorkerContext,
    future: F,
) -> Result<T, String>
where
    F: Future<Output = T>,
{
    const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);
    let mut future = std::pin::pin!(future);
    let mut sleep = std::pin::pin!(tokio::time::sleep(CANCEL_POLL_INTERVAL));

    std::future::poll_fn(|cx| {
        if context.cancellation.is_cancelled(job_id) {
            return Poll::Ready(Err("cancelled".into()));
        }
        if let Poll::Ready(value) = future.as_mut().poll(cx) {
            return Poll::Ready(Ok(value));
        }
        while sleep.as_mut().poll(cx).is_ready() {
            sleep
                .as_mut()
                .reset(tokio::time::Instant::now() + CANCEL_POLL_INTERVAL);
        }
        Poll::Pending
    })
    .await
}

fn run_in_download_runtime<T, F>(make_future: impl FnOnce() -> F) -> Result<T, String>
where
    F: Future<Output = Result<T, String>>,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("Could not initialize download runtime: {error}"))?;

    let result = runtime.block_on(async { make_future().await });
    runtime.shutdown_background();
    result
}

fn download_to_partial(
    job_id: &str,
    context: &WorkerContext,
    url: &str,
    description: &str,
    mut output: File,
) -> Result<(), String> {
    // Large Whisper weights can take hours on slow connections. Keep both a
    // finite total deadline and a per-read inactivity timeout so stalled
    // transfers fail promptly without aborting active slow downloads.
    const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(4 * 60 * 60);
    const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
    const READ_TIMEOUT: Duration = Duration::from_secs(30);

    run_in_download_runtime(|| async {
        let client = reqwest::Client::builder()
            .user_agent("ReaSpeech/0.1")
            .timeout(DOWNLOAD_TIMEOUT)
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .build()
            .map_err(|error| error.to_string())?;
        let response = run_cancellable(job_id, context, client.get(url).send())
            .await?
            .map_err(|error| format!("{description} download failed: {error}"))?;
        let mut response = response
            .error_for_status()
            .map_err(|error| format!("{description} download failed: {error}"))?;
        let total = response.content_length().unwrap_or(0);
        let mut downloaded = 0_u64;
        let mut last_reported_percent = None;
        let progress_message = download_progress_message(description);

        loop {
            let Some(chunk) = run_cancellable(job_id, context, response.chunk())
                .await?
                .map_err(|error| format!("{description} download failed: {error}"))?
            else {
                break;
            };
            output
                .write_all(&chunk)
                .map_err(|error| format!("Could not save model: {error}"))?;
            downloaded += chunk.len() as u64;
            let percent = if total == 0 {
                0
            } else {
                downloaded.saturating_mul(100) / total
            };
            if percent < 100 && last_reported_percent != Some(percent) {
                emit_stage(job_id, &progress_message, percent);
                last_reported_percent = Some(percent);
            }
        }

        output
            .flush()
            .map_err(|error| format!("Could not save model: {error}"))
    })
}

fn download_progress_message(description: &str) -> String {
    format!("Downloading {description}")
}

#[cfg(test)]
mod tests {
    use super::{
        create_partial, download_progress_message, download_to_partial, finish_download,
        lock_destination, run_cancellable, run_in_download_runtime,
    };
    use crate::common::WorkerContext;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn download_progress_identifies_the_asset() {
        assert_eq!(
            download_progress_message("model weights"),
            "Downloading model weights"
        );
    }

    #[test]
    fn concurrent_partials_cannot_replace_the_published_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-download-{unique}"));
        fs::create_dir(&directory).unwrap();
        let destination = directory.join("model.safetensors");
        let (first_path, mut first) = create_partial(&destination).unwrap();
        let (second_path, mut second) = create_partial(&destination).unwrap();
        assert_ne!(first_path, second_path);
        first.write_all(b"complete first model").unwrap();
        second.write_all(b"second model").unwrap();
        drop(first);
        drop(second);

        let context = WorkerContext::default();
        let lock = lock_destination(&destination, "job-1", &context).unwrap();
        finish_download(&first_path, &destination, "job-1", &context).unwrap();
        finish_download(&second_path, &destination, "job-1", &context).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"complete first model");
        assert!(!first_path.exists());
        assert!(!second_path.exists());
        drop(lock);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn destination_lock_serializes_downloads() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-lock-{unique}"));
        fs::create_dir(&directory).unwrap();
        let destination = directory.join("model.safetensors");
        let context = WorkerContext::default();
        let first = lock_destination(&destination, "job-1", &context).unwrap();
        let (started_sender, started_receiver) = mpsc::channel();
        let (acquired_sender, acquired_receiver) = mpsc::channel();
        let contender_context = context.clone();
        let contender = std::thread::spawn(move || {
            started_sender.send(()).unwrap();
            let _second = lock_destination(&destination, "job-2", &contender_context).unwrap();
            acquired_sender.send(()).unwrap();
        });
        started_receiver.recv().unwrap();
        assert!(acquired_receiver
            .recv_timeout(Duration::from_millis(100))
            .is_err());
        drop(first);
        acquired_receiver
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        contender.join().unwrap();
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cancellation_interrupts_destination_lock_wait() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-lock-cancel-{unique}"));
        fs::create_dir(&directory).unwrap();
        let destination = directory.join("model.safetensors");
        let context = WorkerContext::default();
        let first = lock_destination(&destination, "holder", &context).unwrap();

        let (started_sender, started_receiver) = mpsc::channel();
        let (done_sender, done_receiver) = mpsc::channel();
        let waiter_context = context.clone();
        let waiter_destination = destination.clone();
        let waiter = std::thread::spawn(move || {
            started_sender.send(()).unwrap();
            let result = lock_destination(&waiter_destination, "waiter", &waiter_context);
            done_sender.send(result.map(|_| ())).unwrap();
        });

        started_receiver.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        context.cancellation.cancel("waiter");
        let result = done_receiver.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(result, Err("cancelled".into()));

        waiter.join().unwrap();
        drop(first);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cancellation_interrupts_stalled_download_headers() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-dl-header-cancel-{unique}"));
        fs::create_dir(&directory).unwrap();
        let destination = directory.join("model.safetensors");
        let (partial, output) = create_partial(&destination).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (accepted_tx, accepted_rx) = mpsc::channel();
        let (stop_tx, stop_rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0_u8; 512];
            let _ = stream.read(&mut req_buf);
            accepted_tx.send(()).unwrap();
            let _ = stop_rx.recv_timeout(Duration::from_secs(5));
        });

        let context = WorkerContext::default();
        let worker_context = context.clone();
        let url = format!("http://{addr}/model.safetensors");
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = download_to_partial(
                "dl-header-job",
                &worker_context,
                &url,
                "model weights",
                output,
            );
            done_tx.send(result).unwrap();
        });

        accepted_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        context.cancellation.cancel("dl-header-job");
        let result = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(result, Err("cancelled".into()));

        let _ = stop_tx.send(());
        worker.join().unwrap();
        server.join().unwrap();
        let _ = fs::remove_file(partial);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cancellation_interrupts_stalled_download_body() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-dl-body-cancel-{unique}"));
        fs::create_dir(&directory).unwrap();
        let destination = directory.join("model.safetensors");
        let (partial, output) = create_partial(&destination).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (sent_tx, sent_rx) = mpsc::channel();
        let (stop_tx, stop_rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0_u8; 512];
            let _ = stream.read(&mut req_buf);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\nhello")
                .unwrap();
            stream.flush().unwrap();
            sent_tx.send(()).unwrap();
            let _ = stop_rx.recv_timeout(Duration::from_secs(5));
        });

        let context = WorkerContext::default();
        let worker_context = context.clone();
        let url = format!("http://{addr}/model.safetensors");
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = download_to_partial(
                "dl-body-job",
                &worker_context,
                &url,
                "model weights",
                output,
            );
            done_tx.send(result).unwrap();
        });

        sent_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        context.cancellation.cancel("dl-body-job");
        let result = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(result, Err("cancelled".into()));

        let _ = stop_tx.send(());
        worker.join().unwrap();
        server.join().unwrap();
        let _ = fs::remove_file(partial);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn cancellation_does_not_wait_for_stalled_blocking_tasks() {
        let context = WorkerContext::default();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let worker_context = context.clone();
        let (done_tx, done_rx) = mpsc::channel();

        let worker = std::thread::spawn(move || {
            let result = run_in_download_runtime(|| async {
                run_cancellable("blocking-job", &worker_context, async {
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = started_tx.send(());
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                    })
                    .await;
                })
                .await
            });
            done_tx.send(result).unwrap();
        });

        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        context.cancellation.cancel("blocking-job");
        let result = done_rx.recv_timeout(Duration::from_millis(500)).unwrap();
        assert_eq!(result, Err("cancelled".into()));

        let _ = release_tx.send(());
        worker.join().unwrap();
    }
}
#[cfg(all(test, windows))]
mod finalize_tests {
    use super::finish_download;
    use crate::common::WorkerContext;
    use std::fs::{self, File, OpenOptions};
    use std::io::Write;
    use std::os::windows::fs::OpenOptionsExt;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn retries_publish_while_another_process_holds_the_partial_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("reaspeech-finalize-{unique}"));
        fs::create_dir(&directory).unwrap();
        let partial = directory.join("model.part");
        let destination = directory.join("model.safetensors");
        let mut file = File::create(&partial).unwrap();
        file.write_all(b"model weights").unwrap();
        drop(file);

        // Denying FILE_SHARE_DELETE makes the first rename fail with error 32.
        let blocker = OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&partial)
            .unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            drop(blocker);
        });

        let context = WorkerContext::default();
        finish_download(&partial, &destination, "job-1", &context).unwrap();
        release.join().unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"model weights");
        fs::remove_file(destination).unwrap();
        fs::remove_dir(directory).unwrap();
    }
}
