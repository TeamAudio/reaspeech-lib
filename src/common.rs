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
        if guard.contains(job_id) {
            return true;
        }
        let (guard, _) = self
            .notify
            .wait_timeout(guard, timeout)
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
