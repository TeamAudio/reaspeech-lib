use crate::api::{push_event, Event};
use std::collections::HashSet;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Default)]
pub struct Cancellation {
    cancelled: Arc<Mutex<HashSet<String>>>,
    notify: Arc<Condvar>,
}

impl Cancellation {
    pub fn cancel(&self, job_id: &str) {
        self.cancelled
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(job_id.to_owned());
        self.notify.notify_all();
    }

    pub fn is_cancelled(&self, job_id: &str) -> bool {
        self.cancelled
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(job_id)
    }

    pub fn wait_timeout(&self, job_id: &str, timeout: Duration) -> bool {
        let guard = self
            .cancelled
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (guard, _) = self
            .notify
            .wait_timeout_while(guard, timeout, |cancelled| !cancelled.contains(job_id))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.contains(job_id)
    }

    pub fn finish(&self, job_id: &str) {
        self.cancelled
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(job_id);
    }
}

#[derive(Clone, Default)]
pub struct WorkerContext {
    pub cancellation: Cancellation,
}

pub fn emit_progress(job_id: &str, message: &str, completed: u64, total: u64) {
    push_event(
        job_id,
        Event::Progress {
            job_id: job_id.to_owned(),
            completed,
            total,
            message: message.to_owned(),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::Cancellation;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn wait_timeout_ignores_unrelated_cancellations() {
        let cancellation = Cancellation::default();
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let waiter_cancellation = cancellation.clone();

        let waiter = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            let cancelled = waiter_cancellation.wait_timeout("job-a", Duration::from_secs(2));
            done_tx.send(cancelled).unwrap();
        });

        started_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        cancellation.cancel("job-b");
        assert!(done_rx.recv_timeout(Duration::from_millis(50)).is_err());

        cancellation.cancel("job-a");
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)), Ok(true));
        waiter.join().unwrap();

        assert!(!cancellation.wait_timeout("job-c", Duration::from_millis(20)));
    }
}
