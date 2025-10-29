use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor, IndexOp};
use candle_transformers::generation::LogitsProcessor;
use tokenizers::Tokenizer;

// =======================================================
// Model Definitions
// =======================================================
pub enum LoadedModel {
    Qwen2(candle_transformers::models::quantized_qwen2::ModelWeights),
    Llama(candle_transformers::models::quantized_llama::ModelWeights),
}

pub struct ChatModel {
    pub model: LoadedModel,
    pub device: Device,
    pub tokenizer: Tokenizer,
}

// =======================================================
// ChatModel Implementation
// =======================================================
impl ChatModel {
    pub fn load_model(model_path: &str, tokenizer_path: &str) -> Result<Self> {
        use std::fs::File;
        use std::io::BufReader;
        use candle_core::quantized::gguf_file;
        use candle_transformers::models::{quantized_llama, quantized_qwen2};

        let device = Device::Cpu;
        let mut reader = BufReader::new(File::open(model_path)?);
        let content = gguf_file::Content::read(&mut reader)?;
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "unknown".to_string());

        println!("🔍 Detected architecture: {arch}");

        let model = if arch.contains("qwen") {
            let weights = quantized_qwen2::ModelWeights::from_gguf(content, &mut reader, &device)?;
            LoadedModel::Qwen2(weights)
        } else {
            let weights = quantized_llama::ModelWeights::from_gguf(content, &mut reader, &device)?;
            LoadedModel::Llama(weights)
        };

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow!("failed to load tokenizer: {e}"))?;

        Ok(Self {
            model,
            device,
            tokenizer,
        })
    }

    pub fn generate(&mut self, prompt: &str, max_new_tokens: usize) -> Result<String> {
        // Encode prompt
        let input_ids = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow!("tokenizer encode error: {e}"))?
            .get_ids()
            .to_vec();

        let mut start_pos = 0usize;
        let input_tensor = Tensor::new(&*input_ids, &self.device)?.unsqueeze(0)?;
        let mut logits = self.model.forward(&input_tensor, start_pos)?;
        start_pos += input_ids.len();

        let mut logits_processor = LogitsProcessor::new(42, Some(0.7), None);
        let mut output_tokens: Vec<u32> = Vec::new();

        // Generation loop
        for _ in 0..max_new_tokens {
            let dims = logits.dims();
            let last_logits = match dims {
                [_, t, _] if *t >= 1 => logits.i((.., (t - 1)..*t, ..))?.squeeze(0)?,
                [t, _] if *t >= 1 => logits.i(((t - 1)..*t, ..))?.squeeze(0)?,
                _ => logits.clone(),
            };

            let next_token = logits_processor.sample(&last_logits)?;
            if next_token == 2u32 {
                break;
            }

            output_tokens.push(next_token);
            let step = Tensor::new(&[next_token], &self.device)?.unsqueeze(0)?;
            logits = self.model.forward(&step, start_pos)?;
            start_pos += 1;
        }

        let full_output = self
            .tokenizer
            .decode(&output_tokens, true)
            .map_err(|e| anyhow!("tokenizer decode error: {e}"))?;

        Ok(full_output.trim().to_string())
    }
}

// =======================================================
// LoadedModel Implementation
// =======================================================
impl LoadedModel {
    pub fn forward(&mut self, input: &Tensor, pos: usize) -> Result<Tensor> {
        match self {
            LoadedModel::Qwen2(m) => {
                let out = m
                    .forward(input, pos)
                    .map_err(|e| anyhow!("Qwen2 forward failed: {e}"))?;
                Ok(out)
            }
            LoadedModel::Llama(m) => {
                let out = m
                    .forward(input, pos)
                    .map_err(|e| anyhow!("Llama forward failed: {e}"))?;
                Ok(out)
            }
        }
    }
}
