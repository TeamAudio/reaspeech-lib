pub const WHISPER_MODELS: &[&str] = &["small", "medium", "large-v3", "large-v3-turbo"];
pub const PARAKEET_MODELS: &[&str] = &["parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3"];

pub const MEL_FILTERS_80_URL: &str =
    "https://raw.githubusercontent.com/huggingface/candle/main/candle-examples/examples/whisper/melfilters.bytes";
pub const MEL_FILTERS_128_URL: &str =
    "https://raw.githubusercontent.com/huggingface/candle/main/candle-examples/examples/whisper/melfilters128.bytes";

pub const VAD_MODEL_FILENAME: &str = "silero-vad-v6.2.1.onnx";
pub const VAD_MODEL_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx";

pub const PARAKEET_USE_FP32: bool = cfg!(any(feature = "cuda", feature = "metal"));

pub fn is_parakeet_model(model_name: &str) -> bool {
    PARAKEET_MODELS.contains(&model_name)
}

pub fn whisper_model_url(model_name: &str, filename: &str) -> String {
    format!("https://huggingface.co/openai/whisper-{model_name}/resolve/main/{filename}")
}

pub fn parakeet_model_url(model_name: &str, filename: &str) -> String {
    format!("https://huggingface.co/istupakov/{model_name}-onnx/resolve/main/{filename}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_whisper_model_url() {
        assert_eq!(
            whisper_model_url("large-v3-turbo", "model.safetensors"),
            "https://huggingface.co/openai/whisper-large-v3-turbo/resolve/main/model.safetensors"
        );
    }

    #[test]
    fn builds_parakeet_model_url() {
        assert_eq!(
            parakeet_model_url("parakeet-tdt-0.6b-v3", "encoder-model.int8.onnx"),
            "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.int8.onnx"
        );
    }

    #[test]
    fn recognizes_parakeet_models() {
        assert!(is_parakeet_model("parakeet-tdt-0.6b-v2"));
        assert!(is_parakeet_model("parakeet-tdt-0.6b-v3"));
        assert!(!is_parakeet_model("small"));
    }
}
