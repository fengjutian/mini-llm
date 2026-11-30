//! LoRA fine-tuning: freezing, optimizer updates and adapter serialization.

use mini_llm_data::TextDataset;
use mini_llm_model::{ModelConfig, TinyGpt};
use mini_llm_nn::Rng;
use mini_llm_train::{load_lora_adapters, save_lora_adapters, TrainConfig, Trainer};

fn adapter_values(model: &TinyGpt) -> Vec<f32> {
    model
        .lora_adapters()
        .iter()
        .flat_map(|(_, value)| value.value().data().to_vec())
        .collect()
}

#[test]
fn lora_training_updates_only_adapters() {
    let mut rng = Rng::new(3);
    let base = TinyGpt::new(ModelConfig::modern(16), &mut rng).unwrap();
    let model = base.with_lora(2, 4.0, &mut rng).unwrap();
    let tokens: Vec<usize> = (0..256).map(|index| index % 16).collect();
    let dataset = TextDataset::new(tokens, 8).unwrap();
    let config = TrainConfig {
        steps: 4,
        batch_size: 2,
        learning_rate: 0.01,
        weight_decay: 0.0,
        seed: 9,
    };
    let mut trainer = Trainer::new(model, dataset, config);

    let before_adapters = adapter_values(trainer.model());
    let before_embedding = trainer.model().all_parameters()[0].value().data().to_vec();
    for _ in 0..4 {
        trainer.step().unwrap();
    }
    let after_adapters = adapter_values(trainer.model());
    assert_ne!(before_adapters, after_adapters, "adapters should train");
    assert_eq!(
        before_embedding,
        trainer.model().all_parameters()[0].value().data(),
        "base weights stay frozen"
    );
}

#[test]
fn lora_adapters_roundtrip_through_safetensors() {
    let mut rng = Rng::new(4);
    let source = TinyGpt::new(ModelConfig::modern(16), &mut rng)
        .unwrap()
        .with_lora(2, 4.0, &mut rng)
        .unwrap();
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("lora.safetensors");
    save_lora_adapters(&path, &source).unwrap();
    assert_eq!(mini_llm_train::read_lora_metadata(&path).unwrap(), (2, 2.0));

    let target = TinyGpt::new(ModelConfig::modern(16), &mut rng)
        .unwrap()
        .with_lora(2, 4.0, &mut rng)
        .unwrap();
    load_lora_adapters(&path, &target).unwrap();
    assert_eq!(adapter_values(&source), adapter_values(&target));
}

#[test]
fn native_checkpoint_rejects_lora_models() {
    let mut rng = Rng::new(5);
    let model = TinyGpt::new(ModelConfig::modern(16), &mut rng)
        .unwrap()
        .with_lora(2, 4.0, &mut rng)
        .unwrap();
    let tokenizer = mini_llm_data::Tokenizer::from(
        mini_llm_data::CharTokenizer::from_characters(
            (0..16)
                .map(|index| char::from(b'a' + index as u8))
                .collect(),
        )
        .unwrap(),
    );
    let temporary = tempfile::tempdir().unwrap();
    let error = mini_llm_train::save_checkpoint(temporary.path().join("x.bin"), &model, &tokenizer)
        .unwrap_err();
    assert!(error.to_string().contains("LoRA"), "{error}");
}

#[test]
fn safetensors_export_rejects_lora_models() {
    let mut rng = Rng::new(6);
    let model = TinyGpt::new(ModelConfig::modern(16), &mut rng)
        .unwrap()
        .with_lora(2, 4.0, &mut rng)
        .unwrap();
    let temporary = tempfile::tempdir().unwrap();
    let error = mini_llm_train::save_safetensors(temporary.path().join("w.safetensors"), &model)
        .unwrap_err();
    assert!(error.to_string().contains("LoRA"), "{error}");
}
