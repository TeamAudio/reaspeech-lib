use crate::common::Cancellation;
use ndarray::{Array1, Array2, Array3};
use ort::{inputs, session::Session, value::Tensor};
use std::path::Path;
use std::sync::OnceLock;

const SAMPLE_RATE: usize = 16_000;
const FRAME_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const STATE_DIM: usize = 128;
const VAD_THRESHOLD: f32 = 0.5;
const MIN_SPEECH_SAMPLES: usize = SAMPLE_RATE / 4;
const MIN_SILENCE_SAMPLES: usize = SAMPLE_RATE / 10;
const SPEECH_PAD_SAMPLES: usize = SAMPLE_RATE * 30 / 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpeechRegion {
    pub start: usize,
    pub end: usize,
}

pub(super) fn ort_environment() -> Result<&'static ort::environment::Environment, String> {
    // ort permits only one environment per process; reuse it across VAD and ASR jobs.
    static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::init().build().map_err(|error| error.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

pub struct SileroVad {
    session: Session,
    state: Array3<f32>,
    context: [f32; CONTEXT_SAMPLES],
}

impl SileroVad {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let session = Session::builder(ort_environment()?)
            .map_err(|error| error.to_string())?
            .with_intra_threads(1)
            .map_err(|error| error.to_string())?
            .commit_from_file(path)
            .map_err(|error| format!("Could not load Silero VAD model: {error}"))?;
        Ok(Self {
            session,
            state: Array3::zeros((2, 1, STATE_DIM)),
            context: [0.0; CONTEXT_SAMPLES],
        })
    }

    pub fn process(&mut self, samples: &[f32]) -> Result<f32, String> {
        if samples.len() != FRAME_SAMPLES {
            return Err(format!(
                "Silero VAD expected {FRAME_SAMPLES} samples, got {}",
                samples.len()
            ));
        }
        let mut input = Vec::with_capacity(CONTEXT_SAMPLES + FRAME_SAMPLES);
        input.extend_from_slice(&self.context);
        input.extend(samples.iter().map(|sample| sample.clamp(-1.0, 1.0)));
        let input = Tensor::from_array(
            Array2::from_shape_vec((1, CONTEXT_SAMPLES + FRAME_SAMPLES), input)
                .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let state = Tensor::from_array(self.state.clone()).map_err(|error| error.to_string())?;
        let sample_rate = Tensor::from_array(Array1::from_vec(vec![16_000i64]))
            .map_err(|error| error.to_string())?;
        let outputs = self
            .session
            .run(inputs!["input" => input, "state" => state, "sr" => sample_rate])
            .map_err(|error| format!("Silero VAD inference failed: {error}"))?;
        let (_, probabilities): (_, &[f32]) = outputs["output"]
            .try_extract_tensor()
            .map_err(|error| error.to_string())?;
        let probability = probabilities
            .first()
            .copied()
            .ok_or("Silero VAD returned no probability")?;
        let (_, next_state): (_, &[f32]) = outputs["stateN"]
            .try_extract_tensor()
            .map_err(|error| error.to_string())?;
        self.state
            .as_slice_mut()
            .ok_or("Silero VAD state is not contiguous")?
            .copy_from_slice(next_state);
        self.context
            .copy_from_slice(&samples[FRAME_SAMPLES - CONTEXT_SAMPLES..]);
        Ok(probability.clamp(0.0, 1.0))
    }
}

pub(super) fn detect_speech(
    pcm: &[f32],
    vad_model: &Path,
    max_window_samples: usize,
    job_id: &str,
    cancellation: &Cancellation,
) -> Result<Vec<SpeechRegion>, String> {
    let mut vad = SileroVad::from_file(vad_model)?;
    let mut regions = Vec::new();
    let mut speech_start = None;
    let mut silence_start = None;
    for (index, frame) in pcm.chunks(FRAME_SAMPLES).enumerate() {
        if cancellation.is_cancelled(job_id) {
            return Err("cancelled".into());
        }
        let mut padded = [0f32; FRAME_SAMPLES];
        padded[..frame.len()].copy_from_slice(frame);
        let probability = vad.process(&padded)?;
        let position = index * FRAME_SAMPLES;
        if probability >= VAD_THRESHOLD {
            speech_start.get_or_insert(position);
            silence_start = None;
        } else if let Some(start) = speech_start {
            let silence = *silence_start.get_or_insert(position);
            if position.saturating_sub(silence) >= MIN_SILENCE_SAMPLES {
                push_speech_region(&mut regions, start, silence, pcm.len());
                speech_start = None;
                silence_start = None;
            }
        }
    }
    if let Some(start) = speech_start {
        push_speech_region(&mut regions, start, pcm.len(), pcm.len());
    }
    Ok(group_speech_regions(
        merge_regions(regions),
        max_window_samples,
    ))
}

fn push_speech_region(regions: &mut Vec<SpeechRegion>, start: usize, end: usize, audio_len: usize) {
    if end.saturating_sub(start) >= MIN_SPEECH_SAMPLES {
        regions.push(SpeechRegion {
            start: start.saturating_sub(SPEECH_PAD_SAMPLES),
            end: (end + SPEECH_PAD_SAMPLES).min(audio_len),
        });
    }
}

fn merge_regions(regions: Vec<SpeechRegion>) -> Vec<SpeechRegion> {
    let mut merged: Vec<SpeechRegion> = Vec::new();
    for region in regions {
        if let Some(previous) = merged.last_mut() {
            if region.start <= previous.end {
                previous.end = previous.end.max(region.end);
                continue;
            }
        }
        merged.push(region);
    }
    merged
}

/// Turn the short islands emitted by Silero into model-sized context windows.
/// Gaps inside each window are intentionally kept so punctuation and sentence
/// context remain available to the model.
pub(super) fn group_speech_regions(
    regions: Vec<SpeechRegion>,
    max_window_samples: usize,
) -> Vec<SpeechRegion> {
    let mut grouped: Vec<SpeechRegion> = Vec::new();
    for region in regions {
        if let Some(window) = grouped.last_mut() {
            if region.end.saturating_sub(window.start) <= max_window_samples {
                window.end = region.end;
                continue;
            }
        }
        grouped.push(region);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a downloaded Silero VAD model"]
    fn vad_sessions_share_environment_across_jobs() {
        let path = std::env::var_os("REASPEECH_TEST_VAD_MODEL")
            .map(std::path::PathBuf::from)
            .expect("set REASPEECH_TEST_VAD_MODEL to a downloaded Silero VAD model");
        // Exercise both concurrent initialization and later jobs after sessions drop.
        for _ in 0..2 {
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    let path = &path;
                    scope.spawn(move || {
                        let mut vad = SileroVad::from_file(path).unwrap();
                        for _ in 0..3 {
                            let probability = vad.process(&[0.0; FRAME_SAMPLES]).unwrap();
                            assert!((0.0..=1.0).contains(&probability));
                        }
                    });
                }
            });
        }
    }
}
