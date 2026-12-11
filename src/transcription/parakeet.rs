use super::emit_stage;
use super::inference::{
    ensure_not_cancelled, log_job, probability_from_log_probs, profile_job, profiling_enabled,
    samples_to_ms, TranscriptSegment, TranscriptWord, SAMPLE_RATE,
};
use super::models::ParakeetBundle;
use super::vad::{detect_speech, ort_environment, SpeechRegion};
use crate::common::{Cancellation, WorkerContext};
use ndarray::{s, Array1, Array2, Array3};
use ort::inputs;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::Session;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

const HOP_LENGTH: usize = 160;
const DEFAULT_FEATURES_SIZE: usize = 128;
const DEFAULT_SUBSAMPLING_FACTOR: usize = 8;
const DEFAULT_MAX_TOKENS_PER_STEP: usize = 10;
const MIN_PREPROCESSOR_SAMPLES: usize = 320;
const PARAKEET_WINDOW_SAMPLES: usize = 30 * SAMPLE_RATE;
const PARAKEET_MAX_CHUNK_SAMPLES: usize = 45 * SAMPLE_RATE;
const PARAKEET_MIN_TAIL_SAMPLES: usize = 2 * SAMPLE_RATE;
const SPLIT_SEARCH_RADIUS_SAMPLES: usize = 2 * SAMPLE_RATE;
const SPLIT_RMS_WINDOW_SAMPLES: usize = SAMPLE_RATE / 20;

#[derive(Deserialize)]
struct ParakeetConfig {
    #[serde(default = "default_features_size")]
    features_size: usize,
    #[serde(default = "default_subsampling_factor")]
    subsampling_factor: usize,
    #[serde(default = "default_max_tokens_per_step")]
    max_tokens_per_step: usize,
}

fn default_features_size() -> usize {
    DEFAULT_FEATURES_SIZE
}

fn default_subsampling_factor() -> usize {
    DEFAULT_SUBSAMPLING_FACTOR
}

fn default_max_tokens_per_step() -> usize {
    DEFAULT_MAX_TOKENS_PER_STEP
}

struct Vocabulary {
    id_to_token: Vec<String>,
    blank_id: usize,
}

impl Vocabulary {
    fn from_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|error| format!("Could not open Parakeet vocabulary: {error}"))?;
        let reader = BufReader::new(file);
        let mut id_to_token = Vec::new();
        let mut blank_id = None;

        for line in reader.lines() {
            let line =
                line.map_err(|error| format!("Could not read Parakeet vocabulary: {error}"))?;
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                continue;
            }
            let (token, id_text) = line
                .rsplit_once(' ')
                .ok_or_else(|| format!("Invalid Parakeet vocabulary line: {line}"))?;
            let id: usize = id_text
                .parse()
                .map_err(|error| format!("Invalid Parakeet token ID `{id_text}`: {error}"))?;
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            if token == "<blk>" || token == "<blank>" {
                blank_id = Some(id);
            }
            id_to_token[id] = token.to_owned();
        }

        if id_to_token.is_empty() {
            return Err("Parakeet vocabulary is empty".into());
        }
        let blank_id = blank_id.unwrap_or(id_to_token.len() - 1);
        Ok(Self {
            id_to_token,
            blank_id,
        })
    }

    fn size(&self) -> usize {
        self.id_to_token.len()
    }

    fn get(&self, id: usize) -> Option<&str> {
        self.id_to_token.get(id).map(String::as_str)
    }
}

struct EmittedToken {
    token_id: usize,
    start_frame: usize,
    end_frame: usize,
    log_prob: f64,
}

struct WordPiece {
    text: String,
    start_seconds: f32,
    end_seconds: f32,
    log_probs: Vec<f64>,
}

struct DecodeProgress<'a> {
    job_id: &'a str,
    chunk_index: usize,
    chunk_count: usize,
    completed_samples: usize,
    chunk_samples: usize,
    total_samples: usize,
}

struct ParakeetSessions {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    state_layers: usize,
    state_hidden_dim: usize,
}

impl ParakeetSessions {
    fn load(bundle: &ParakeetBundle) -> Result<Self, String> {
        let encoder_threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 8);
        let preprocessor = build_session(&bundle.preprocessor, 1)?;
        let encoder = build_session(&bundle.encoder, encoder_threads)?;
        let decoder_joint = build_session(&bundle.decoder_joint, 1)?;
        let (state_layers, state_hidden_dim) = state_dimensions(&decoder_joint);
        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            state_layers,
            state_hidden_dim,
        })
    }

    fn extract_features(&mut self, pcm: &[f32]) -> Result<(Array3<f32>, Array1<i64>), String> {
        let padded_len = pcm.len().max(MIN_PREPROCESSOR_SAMPLES);
        let mut waveform = vec![0.0f32; padded_len];
        waveform[..pcm.len()].copy_from_slice(pcm);
        let waveforms = Array2::from_shape_vec((1, padded_len), waveform)
            .map_err(|error| error.to_string())?;
        let waveforms_lens = Array1::from_vec(vec![padded_len as i64]);
        let outputs = self
            .preprocessor
            .run(inputs![
                "waveforms" => ort::value::Value::from_array(waveforms).map_err(|e| e.to_string())?,
                "waveforms_lens" => ort::value::Value::from_array(waveforms_lens).map_err(|e| e.to_string())?,
            ])
            .map_err(|error| format!("Parakeet preprocessor failed: {error}"))?;
        let features = extract_3d_f32(&outputs["features"], "preprocessor features")?;
        let features_lens = extract_1d_i64(&outputs["features_lens"], "preprocessor lengths")?;
        Ok((features, features_lens))
    }

    fn encode(
        &mut self,
        features: Array3<f32>,
        features_lens: Array1<i64>,
    ) -> Result<(Array3<f32>, usize), String> {
        let outputs = self
            .encoder
            .run(inputs![
                "audio_signal" => ort::value::Value::from_array(features).map_err(|e| e.to_string())?,
                "length" => ort::value::Value::from_array(features_lens).map_err(|e| e.to_string())?,
            ])
            .map_err(|error| format!("Parakeet encoder failed: {error}"))?;
        let encoder_out = extract_3d_f32(&outputs["outputs"], "encoder outputs")?;
        let encoded_lens = extract_1d_i64(&outputs["encoded_lengths"], "encoder lengths")?;
        let raw_len = encoded_lens
            .first()
            .copied()
            .ok_or("Parakeet encoder returned no encoded_lengths")?;
        let clamped_len = usize::try_from(raw_len.max(0))
            .unwrap_or(0)
            .min(encoder_out.shape()[2]);
        Ok((encoder_out, clamped_len))
    }

    fn greedy_decode(
        &mut self,
        encoder_out: &Array3<f32>,
        encoded_len: usize,
        vocab: &Vocabulary,
        max_tokens_per_step: usize,
        progress: &DecodeProgress<'_>,
        cancellation: &Cancellation,
    ) -> Result<Vec<EmittedToken>, String> {
        let encoder_dim = encoder_out.shape()[1];
        let vocab_size = vocab.size();
        let blank_id = vocab.blank_id;
        let mut state_h = Array3::<f32>::zeros((self.state_layers, 1, self.state_hidden_dim));
        let mut state_c = Array3::<f32>::zeros((self.state_layers, 1, self.state_hidden_dim));

        let mut tokens = Vec::new();
        let mut t = 0usize;
        let mut emitted_tokens = 0usize;
        let mut last_emitted_token = blank_id as i32;
        let mut steps = 0usize;

        while t < encoded_len {
            ensure_not_cancelled(progress.job_id, cancellation)?;
            let frame = encoder_out
                .slice(s![0, .., t])
                .to_owned()
                .to_shape((1, encoder_dim, 1))
                .map_err(|error| format!("Failed to shape encoder frame: {error}"))?
                .to_owned();
            let targets = Array2::from_shape_vec((1, 1), vec![last_emitted_token])
                .map_err(|error| error.to_string())?;
            let target_length = Array1::from_vec(vec![1i32]);

            let outputs = self
                .decoder_joint
                .run(inputs![
                    "encoder_outputs" => ort::value::Value::from_array(frame).map_err(|e| e.to_string())?,
                    "targets" => ort::value::Value::from_array(targets).map_err(|e| e.to_string())?,
                    "target_length" => ort::value::Value::from_array(target_length).map_err(|e| e.to_string())?,
                    "input_states_1" => ort::value::Value::from_array(state_h.clone()).map_err(|e| e.to_string())?,
                    "input_states_2" => ort::value::Value::from_array(state_c.clone()).map_err(|e| e.to_string())?,
                ])
                .map_err(|error| format!("Parakeet decoder failed: {error}"))?;

            let (_, logits) = outputs["outputs"]
                .try_extract_tensor::<f32>()
                .map_err(|error| format!("Failed to extract Parakeet decoder logits: {error}"))?;
            if logits.len() < vocab_size {
                return Err(format!(
                    "Parakeet decoder returned {} logits for vocabulary size {vocab_size}",
                    logits.len()
                ));
            }
            let (token_logits, duration_logits) = logits.split_at(vocab_size);
            let token_id = argmax(token_logits).unwrap_or(blank_id);
            let duration_step = argmax(duration_logits).unwrap_or(0);

            if token_id != blank_id {
                let log_prob = log_softmax_at(token_logits, token_id);
                tokens.push(EmittedToken {
                    token_id,
                    start_frame: t,
                    end_frame: (t + duration_step.max(1)).min(encoded_len),
                    log_prob,
                });
                state_h = extract_3d_f32(&outputs["output_states_1"], "decoder output_states_1")?;
                state_c = extract_3d_f32(&outputs["output_states_2"], "decoder output_states_2")?;
                last_emitted_token = token_id as i32;
                emitted_tokens += 1;
            }

            if duration_step > 0 {
                t += duration_step;
                emitted_tokens = 0;
            } else if token_id == blank_id || emitted_tokens >= max_tokens_per_step {
                t += 1;
                emitted_tokens = 0;
            }

            steps += 1;
            if steps == 1 || steps.is_multiple_of(16) {
                let within_chunk = t
                    .min(encoded_len)
                    .saturating_mul(progress.chunk_samples)
                    / encoded_len.max(1);
                emit_stage(
                    progress.job_id,
                    &format!("Transcribing {}/{}", progress.chunk_index, progress.chunk_count),
                    (progress.completed_samples + within_chunk).saturating_mul(100) as u64
                        / progress.total_samples.max(1) as u64,
                );
            }
        }

        Ok(tokens)
    }
}

pub fn transcribe<F>(
    job_id: &str,
    pcm: &[f32],
    bundle: &ParakeetBundle,
    vad_model: Option<&Path>,
    words: bool,
    context: &WorkerContext,
    mut on_segment: F,
) -> Result<(), String>
where
    F: FnMut(&TranscriptSegment),
{
    let started = Instant::now();
    let profiling = profiling_enabled();
    emit_stage(job_id, "Loading Model", 0);

    let config: ParakeetConfig = serde_json::from_str(
        &fs::read_to_string(&bundle.config)
            .map_err(|error| format!("Could not read Parakeet configuration: {error}"))?,
    )
    .map_err(|error| format!("Invalid Parakeet configuration: {error}"))?;
    if config.features_size != DEFAULT_FEATURES_SIZE {
        return Err(format!(
            "Unsupported Parakeet features_size {}; expected {DEFAULT_FEATURES_SIZE}",
            config.features_size
        ));
    }
    if config.subsampling_factor == 0 {
        return Err("Parakeet subsampling_factor must be positive".into());
    }

    let model_started = Instant::now();
    let vocab = Vocabulary::from_file(&bundle.vocab)?;
    let mut sessions = ParakeetSessions::load(bundle)?;
    log_job(
        job_id,
        &format!(
            "loaded Parakeet TDT ({} tokens) in {:.2?}",
            vocab.size(),
            model_started.elapsed()
        ),
    );
    ensure_not_cancelled(job_id, &context.cancellation)?;

    emit_stage(job_id, "Detecting Speech", 0);
    let vad_started = Instant::now();
    let regions = if let Some(vad_model) = vad_model {
        detect_speech(
            pcm,
            vad_model,
            PARAKEET_WINDOW_SAMPLES,
            job_id,
            &context.cancellation,
        )?
    } else {
        vec![SpeechRegion {
            start: 0,
            end: pcm.len(),
        }]
    };
    profile_job(job_id, profiling, "vad", vad_started.elapsed());
    if regions.is_empty() {
        return Ok(());
    }

    let chunks = split_long_regions(
        pcm,
        regions,
        PARAKEET_WINDOW_SAMPLES,
        PARAKEET_MAX_CHUNK_SAMPLES,
    );
    log_job(
        job_id,
        &format!(
            "Parakeet scheduled {} chunk(s) after {:.2?}",
            chunks.len(),
            started.elapsed()
        ),
    );

    emit_stage(job_id, "Transcribing", 0);
    let total_samples: usize = chunks.iter().map(|chunk| chunk.end - chunk.start).sum();
    let chunk_count = chunks.len();
    let mut completed_samples = 0usize;

    for (index, chunk) in chunks.into_iter().enumerate() {
        let chunk_index = index + 1;
        ensure_not_cancelled(job_id, &context.cancellation)?;
        let chunk_samples = chunk.end - chunk.start;
        let chunk_started = Instant::now();
        log_job(
            job_id,
            &format!(
                "chunk {chunk_index}/{chunk_count}: {:.2}s of speech",
                chunk_samples as f64 / SAMPLE_RATE as f64
            ),
        );
        emit_stage(
            job_id,
            &format!("Transcribing {chunk_index}/{chunk_count}: preprocessor"),
            completed_samples.saturating_mul(100) as u64 / total_samples.max(1) as u64,
        );

        let prep_started = Instant::now();
        let (features, features_lens) = sessions.extract_features(&pcm[chunk.start..chunk.end])?;
        profile_job(job_id, profiling, "parakeet preprocessor", prep_started.elapsed());

        emit_stage(
            job_id,
            &format!("Transcribing {chunk_index}/{chunk_count}: encoder"),
            completed_samples.saturating_mul(100) as u64 / total_samples.max(1) as u64,
        );
        let enc_started = Instant::now();
        let (encoder_out, encoded_len) = sessions.encode(features, features_lens)?;
        profile_job(job_id, profiling, "parakeet encoder", enc_started.elapsed());

        let dec_started = Instant::now();
        let progress = DecodeProgress {
            job_id,
            chunk_index,
            chunk_count,
            completed_samples,
            chunk_samples,
            total_samples,
        };
        let emitted = sessions.greedy_decode(
            &encoder_out,
            encoded_len,
            &vocab,
            config.max_tokens_per_step,
            &progress,
            &context.cancellation,
        )?;
        profile_job(job_id, profiling, "parakeet decoder", dec_started.elapsed());
        log_job(
            job_id,
            &format!(
                "chunk {chunk_index}/{chunk_count} decoded in {:.2?}",
                chunk_started.elapsed()
            ),
        );

        let chunk_start_ms = samples_to_ms(chunk.start);
        let chunk_end_ms = samples_to_ms(chunk.end);
        let segments = build_segments(
            &emitted,
            &vocab,
            config.subsampling_factor,
            chunk_start_ms,
            chunk_end_ms,
            words,
        );
        for segment in segments {
            on_segment(&segment);
        }

        completed_samples += chunk_samples;
        emit_stage(
            job_id,
            "Transcribing",
            completed_samples.saturating_mul(100) as u64 / total_samples.max(1) as u64,
        );
    }

    profile_job(job_id, profiling, "transcription total", started.elapsed());
    Ok(())
}

fn build_session(path: &Path, intra_threads: usize) -> Result<Session, String> {
    Session::builder(ort_environment()?)
        .map_err(|error| error.to_string())?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| error.to_string())?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|error| error.to_string())?
        .with_intra_threads(intra_threads)
        .map_err(|error| error.to_string())?
        .with_inter_threads(1)
        .map_err(|error| error.to_string())?
        .commit_from_file(path)
        .map_err(|error| format!("Could not load {}: {error}", path.display()))
}

fn state_dimensions(session: &Session) -> (usize, usize) {
    session
        .inputs()
        .iter()
        .find(|input| input.name() == "input_states_1")
        .and_then(|input| input.dtype().tensor_shape())
        .and_then(|shape| {
            let layers = shape.first().copied().filter(|&dim| dim > 0)?;
            let hidden = shape.get(2).copied().filter(|&dim| dim > 0)?;
            Some((layers as usize, hidden as usize))
        })
        .unwrap_or((2, 640))
}

fn extract_3d_f32(value: &ort::value::DynValue, label: &str) -> Result<Array3<f32>, String> {
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|error| format!("Failed to extract {label}: {error}"))?;
    let dims = shape.as_ref();
    if dims.len() != 3 {
        return Err(format!("Expected 3D {label}, got shape {dims:?}"));
    }
    Array3::from_shape_vec(
        (dims[0] as usize, dims[1] as usize, dims[2] as usize),
        data.to_vec(),
    )
    .map_err(|error| format!("Invalid {label} shape: {error}"))
}

fn extract_1d_i64(value: &ort::value::DynValue, label: &str) -> Result<Array1<i64>, String> {
    let (_, data) = value
        .try_extract_tensor::<i64>()
        .map_err(|error| format!("Failed to extract {label}: {error}"))?;
    Ok(Array1::from_vec(data.to_vec()))
}

fn argmax(values: &[f32]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
}

fn log_softmax_at(logits: &[f32], index: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .map(|&value| ((value - max) as f64).exp())
        .sum();
    let log_denom = max as f64 + sum.ln();
    logits[index] as f64 - log_denom
}

fn split_long_regions(
    pcm: &[f32],
    regions: Vec<SpeechRegion>,
    target_samples: usize,
    max_samples: usize,
) -> Vec<SpeechRegion> {
    let mut chunks = Vec::new();
    for region in regions {
        let mut start = region.start;
        while region.end.saturating_sub(start) > max_samples {
            let target = start + target_samples;
            let search_start = target
                .saturating_sub(SPLIT_SEARCH_RADIUS_SAMPLES)
                .max(start + PARAKEET_MIN_TAIL_SAMPLES);
            let search_end = (target + SPLIT_SEARCH_RADIUS_SAMPLES)
                .min(region.end.saturating_sub(PARAKEET_MIN_TAIL_SAMPLES));
            let split_at = if search_start < search_end {
                quietest_split_point(pcm, search_start, search_end, target)
            } else {
                target.min(region.end)
            };
            chunks.push(SpeechRegion {
                start,
                end: split_at,
            });
            start = split_at;
        }
        if start < region.end {
            chunks.push(SpeechRegion {
                start,
                end: region.end,
            });
        }
    }
    chunks
}

fn quietest_split_point(pcm: &[f32], start: usize, end: usize, fallback: usize) -> usize {
    let window = SPLIT_RMS_WINDOW_SAMPLES.min(end.saturating_sub(start));
    if window == 0 {
        return fallback;
    }
    let step = (window / 2).max(1);
    let mut best_pos = fallback;
    let mut best_energy = f64::INFINITY;
    let mut pos = start;
    while pos + window <= end {
        let energy: f64 = pcm[pos..pos + window]
            .iter()
            .map(|&sample| (sample as f64) * (sample as f64))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + window / 2;
        }
        pos += step;
    }
    best_pos
}

fn build_segments(
    emitted: &[EmittedToken],
    vocab: &Vocabulary,
    subsampling_factor: usize,
    chunk_start_ms: i64,
    chunk_end_ms: i64,
    include_words: bool,
) -> Vec<TranscriptSegment> {
    let words = group_tokens_into_words(emitted, vocab, subsampling_factor);
    group_words_into_segments(words, chunk_start_ms, chunk_end_ms, include_words)
}

fn is_special_token(token: &str) -> bool {
    (token.starts_with('<') && token.ends_with('>') && token != "<unk>")
        || token == "<blk>"
        || token == "<pad>"
}

fn group_tokens_into_words(
    emitted: &[EmittedToken],
    vocab: &Vocabulary,
    subsampling_factor: usize,
) -> Vec<WordPiece> {
    let frame_seconds = (subsampling_factor * HOP_LENGTH) as f32 / SAMPLE_RATE as f32;
    let mut raw_tokens: Vec<(String, f32, f32, f64)> = Vec::new();
    let mut accumulated_text = String::new();

    for token in emitted {
        let Some(token_text) = vocab.get(token.token_id) else {
            continue;
        };
        if token_text.is_empty() || is_special_token(token_text) {
            continue;
        }
        let mut display = token_text.replace('▁', " ");

        // SentencePiece digits lack the leading ▁ marker after words, producing
        // "at60" instead of "at 60". Keep codes like "A4" and amounts like "$100".
        if !accumulated_text.is_empty()
            && !display.starts_with(' ')
            && display.chars().all(|c| c.is_ascii_digit())
        {
            let trailing_letters = accumulated_text
                .chars()
                .rev()
                .take_while(|c| c.is_alphabetic())
                .count();
            let last_char = accumulated_text.chars().last();
            let is_article_a = trailing_letters == 1 && last_char == Some('a');
            if trailing_letters > 1 || is_article_a {
                display.insert(0, ' ');
            }
        }
        accumulated_text.push_str(&display);
        raw_tokens.push((
            display,
            token.start_frame as f32 * frame_seconds,
            token.end_frame as f32 * frame_seconds,
            token.log_prob,
        ));
    }

    let mut words: Vec<WordPiece> = Vec::new();
    let mut pending_word_break = false;
    for (index, (text, start_seconds, end_seconds, log_prob)) in raw_tokens.iter().enumerate() {
        let trimmed = text.trim_start_matches(' ');
        if trimmed.is_empty() {
            pending_word_break = true;
            continue;
        }
        let has_leading_space = text.starts_with(' ') || pending_word_break;
        pending_word_break = false;
        let in_number = matches!(trimmed, "." | ",")
            && words
                .last()
                .is_some_and(|prev| prev.text.ends_with(|c: char| c.is_ascii_digit()))
            && raw_tokens
                .get(index + 1)
                .is_some_and(|(next, _, _, _)| {
                    next.trim_start_matches(' ')
                        .starts_with(|c: char| c.is_ascii_digit())
                });
        let is_trailing_punct = !in_number
            && trimmed
                .chars()
                .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')'));
        let is_contraction_or_hyphen =
            trimmed.starts_with('\'') || trimmed.starts_with('-');

        if is_trailing_punct {
            if let Some(previous) = words.last_mut() {
                previous.text.push_str(trimmed);
                previous.end_seconds = previous.end_seconds.max(*end_seconds);
                previous.log_probs.push(*log_prob);
                continue;
            }
        }

        let starts_word =
            words.is_empty() || (has_leading_space && !is_contraction_or_hyphen);
        if starts_word {
            words.push(WordPiece {
                text: trimmed.to_owned(),
                start_seconds: *start_seconds,
                end_seconds: *end_seconds,
                log_probs: vec![*log_prob],
            });
        } else if let Some(previous) = words.last_mut() {
            previous.text.push_str(trimmed);
            previous.end_seconds = previous.end_seconds.max(*end_seconds);
            previous.log_probs.push(*log_prob);
        }
    }

    words
}

fn group_words_into_segments(
    words: Vec<WordPiece>,
    chunk_start_ms: i64,
    chunk_end_ms: i64,
    include_words: bool,
) -> Vec<TranscriptSegment> {
    let mut segments = Vec::new();
    let mut current: Vec<WordPiece> = Vec::new();

    for word in words {
        let ends_sentence = word.text.ends_with(['.', '?', '!']);
        current.push(word);
        if ends_sentence {
            if let Some(segment) = finalize_segment(&current, chunk_start_ms, chunk_end_ms, include_words) {
                segments.push(segment);
            }
            current.clear();
        }
    }
    if let Some(segment) = finalize_segment(&current, chunk_start_ms, chunk_end_ms, include_words) {
        segments.push(segment);
    }

    segments
}

fn finalize_segment(
    words: &[WordPiece],
    chunk_start_ms: i64,
    chunk_end_ms: i64,
    include_words: bool,
) -> Option<TranscriptSegment> {
    let first = words.first()?;
    let last = words.last()?;
    let text = words
        .iter()
        .map(|word| word.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    if text.trim().is_empty() {
        return None;
    }
    let all_log_probs: Vec<f64> = words
        .iter()
        .flat_map(|word| word.log_probs.iter().copied())
        .collect();
    let start_ms = chunk_start_ms + (first.start_seconds * 1000.0).round() as i64;
    let end_ms = (chunk_start_ms + (last.end_seconds * 1000.0).round() as i64)
        .min(chunk_end_ms)
        .max(start_ms);
    let chunk_start_seconds = chunk_start_ms as f32 / 1000.0;
    let chunk_end_seconds = chunk_end_ms as f32 / 1000.0;

    Some(TranscriptSegment {
        start_ms,
        end_ms,
        text,
        probability: probability_from_log_probs(&all_log_probs),
        words: if include_words {
            words
                .iter()
                .map(|word| {
                    let word_start = chunk_start_seconds + word.start_seconds;
                    let word_end = (chunk_start_seconds + word.end_seconds)
                        .min(chunk_end_seconds)
                        .max(word_start);
                    TranscriptWord {
                        word: word.text.clone(),
                        start_seconds: word_start,
                        end_seconds: word_end,
                        probability: probability_from_log_probs(&word.log_probs),
                    }
                })
                .collect()
        } else {
            Vec::new()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab_from_tokens(tokens: &[&str]) -> Vocabulary {
        Vocabulary {
            id_to_token: tokens.iter().map(|s| (*s).to_owned()).collect(),
            blank_id: tokens.len() - 1,
        }
    }

    #[test]
    fn groups_subwords_punctuation_and_digits_into_segments() {
        let vocab = vocab_from_tokens(&[
            "▁Hello", "▁world", ".", "▁It", "'s", "▁like", "1", "0", "0", "▁bucks", "!", "<blk>",
        ]);
        let emitted = vec![
            EmittedToken {
                token_id: 0,
                start_frame: 0,
                end_frame: 3,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 1,
                start_frame: 3,
                end_frame: 6,
                log_prob: (-0.2_f64),
            },
            EmittedToken {
                token_id: 2,
                start_frame: 6,
                end_frame: 7,
                log_prob: (-0.05_f64),
            },
            EmittedToken {
                token_id: 3,
                start_frame: 10,
                end_frame: 12,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 4,
                start_frame: 12,
                end_frame: 13,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 5,
                start_frame: 13,
                end_frame: 16,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 6,
                start_frame: 16,
                end_frame: 17,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 7,
                start_frame: 17,
                end_frame: 18,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 8,
                start_frame: 18,
                end_frame: 19,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 9,
                start_frame: 19,
                end_frame: 22,
                log_prob: (-0.1_f64),
            },
            EmittedToken {
                token_id: 10,
                start_frame: 22,
                end_frame: 23,
                log_prob: (-0.05_f64),
            },
        ];

        let segments = build_segments(&emitted, &vocab, 8, 1_000, 5_000, true);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello world.");
        assert_eq!(segments[0].start_ms, 1_000);
        assert_eq!(segments[0].end_ms, 1_560);
        assert_eq!(segments[0].words.len(), 2);
        assert_eq!(segments[0].words[0].word, "Hello");
        assert_eq!(segments[0].words[1].word, "world.");
        assert!((segments[0].words[1].end_seconds - 1.56).abs() < 0.001);

        assert_eq!(segments[1].text, "It's like 100 bucks!");
        let words: Vec<&str> = segments[1]
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect();
        assert_eq!(words, ["It's", "like", "100", "bucks!"]);
    }

    #[test]
    fn keeps_decimal_numbers_as_single_word() {
        let vocab = vocab_from_tokens(&["▁It", "▁costs", "▁", "3", ".", "5", "▁dollars", ".", "<blk>"]);
        let emitted: Vec<EmittedToken> = (0..8)
            .map(|i| EmittedToken {
                token_id: i,
                start_frame: i,
                end_frame: i + 1,
                log_prob: -0.1,
            })
            .collect();
        let segments = build_segments(&emitted, &vocab, 8, 0, 5_000, true);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "It costs 3.5 dollars.");
        let words: Vec<&str> = segments[0]
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect();
        assert_eq!(words, ["It", "costs", "3.5", "dollars."]);
    }

    #[test]
    fn space_token_separates_words_from_digits() {
        let vocab = vocab_from_tokens(&["▁like", "▁", "1", "0", "0", "▁bucks", "<blk>"]);
        let emitted: Vec<EmittedToken> = (0..6)
            .map(|i| EmittedToken {
                token_id: i,
                start_frame: i,
                end_frame: i + 1,
                log_prob: -0.1,
            })
            .collect();
        let segments = build_segments(&emitted, &vocab, 8, 0, 5_000, true);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "like 100 bucks");
        let words: Vec<&str> = segments[0]
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect();
        assert_eq!(words, ["like", "100", "bucks"]);
    }

    #[test]
    fn splits_long_regions_at_quietest_point() {
        let mut pcm = vec![0.5f32; 70 * SAMPLE_RATE];
        // Create a quiet gap around 30.5 seconds.
        let quiet_start = 30 * SAMPLE_RATE + SAMPLE_RATE / 2;
        for sample in &mut pcm[quiet_start..quiet_start + SAMPLE_RATE / 2] {
            *sample = 0.0;
        }
        let chunks = split_long_regions(
            &pcm,
            vec![SpeechRegion {
                start: 0,
                end: pcm.len(),
            }],
            PARAKEET_WINDOW_SAMPLES,
            PARAKEET_MAX_CHUNK_SAMPLES,
        );
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].end >= quiet_start && chunks[0].end <= quiet_start + SAMPLE_RATE / 2);
        assert_eq!(chunks[0].end, chunks[1].start);
        assert_eq!(chunks[1].end, pcm.len());
    }

    #[test]
    fn parses_vocab_with_trailing_blank_and_crlf() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("reaspeech-vocab-{unique}.txt"));
        fs::write(&path, "<unk> 0\r\n▁hello 1\r\n<blk> 2\r\n").unwrap();
        let vocab = Vocabulary::from_file(&path).unwrap();
        fs::remove_file(&path).unwrap();

        assert_eq!(vocab.size(), 3);
        assert_eq!(vocab.blank_id, 2);
        assert_eq!(vocab.get(1), Some("▁hello"));
    }

    #[test]
    fn log_softmax_sums_to_one() {
        let logits = [1.0f32, 2.0, 0.5];
        let sum: f64 = (0..logits.len())
            .map(|i| log_softmax_at(&logits, i).exp())
            .sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "requires a downloaded Parakeet TDT model"]
    fn parakeet_smoke_test() {
        let directory = std::env::var_os("REASPEECH_TEST_PARAKEET_DIR")
            .map(std::path::PathBuf::from)
            .expect("set REASPEECH_TEST_PARAKEET_DIR to a downloaded Parakeet model directory");
        let use_fp32 = directory.join("encoder-model.onnx").is_file();
        let (encoder, _encoder_data, decoder_joint) =
            super::super::models::parakeet_weight_filenames(use_fp32);
        let bundle = ParakeetBundle {
            config: directory.join("config.json"),
            vocab: directory.join("vocab.txt"),
            preprocessor: directory.join("nemo128.onnx"),
            encoder: directory.join(encoder),
            decoder_joint: directory.join(decoder_joint),
        };
        let context = WorkerContext::default();
        let pcm = match std::env::var("REASPEECH_TEST_AUDIO") {
            Ok(path) => crate::transcription::audio::decode_audio_16khz_mono(
                "parakeet-smoke-test",
                &path,
                &context,
            )
            .unwrap(),
            Err(_) => vec![0.0; SAMPLE_RATE],
        };
        let vad_model = std::env::var_os("REASPEECH_TEST_VAD_MODEL").map(std::path::PathBuf::from);
        let mut segments = Vec::new();
        transcribe(
            "parakeet-smoke-test",
            &pcm,
            &bundle,
            vad_model.as_deref(),
            true,
            &context,
            |segment| {
                segments.push((segment.start_ms, segment.end_ms, segment.text.clone()));
            },
        )
        .unwrap();
        for (start_ms, end_ms, text) in segments {
            eprintln!("{start_ms}-{end_ms}: {text}");
        }
    }
}
