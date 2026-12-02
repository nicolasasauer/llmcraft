//! Beispieldaten für Screenshots und das Arbeiten an der Oberfläche ohne
//! laufende Backends: `LLMCRAFT_DEMO=1` füllt Modelle, Backends und Hardware,
//! `LLMCRAFT_DEMO_VIEW` (chat, settings, start, welcome, library, discover,
//! repo, system) wählt die Szene, `LLMCRAFT_DEMO_MODE=dark` den Dunkelmodus.

use crate::app::{Core, Hardware, View};
use crate::discover::{Discover, DlState, Download};
use crate::state::Loadable;
use crate::workbench::{Msg, Side, Workbench};
use llmc_commands::secrets::{TokenSource, TokenStatus};
use llmc_commands::{ChatStore, Ctx, DoctorReport, FileRow, HwSnapshot, RepoFiles, SettingsHandle};
use llmc_core::{Fact, Metrics, Role};
use llmc_engine::{BackendHealth, Engine, ListResult, ModelEntry, ModelState};
use llmc_gguf::{KvType, ModelSummary};
use llmc_hub::{Hub, RepoHit};
use llmc_hw::{Gpu, GpuReport, Memory};
use std::sync::Arc;

/// Der Zugang zu den Befehlen in der Demo: Einstellungen nur im Speicher, Chats
/// in einem eigenen Ordner, kein Schlüsselbund. Nichts vom Nutzer wird berührt.
pub fn ctx() -> Ctx {
    let chats = ChatStore::open(std::env::temp_dir().join("llmcraft-demo-chats"));
    Ctx::new(Arc::new(Engine::with_defaults()), Arc::new(Hub::with_token(None)), SettingsHandle::in_memory(), Arc::new(chats))
}

const GIB: u64 = 1 << 30;

fn model(backend: &'static str, id: &str, arch: &str, params: &str, quant: &str, size: f64, ctx: u64, loaded: bool, thinking: bool) -> ModelEntry {
    ModelEntry {
        backend,
        id: id.into(),
        state: if loaded { ModelState::Loaded } else { ModelState::NotLoaded },
        architecture: Fact::known(arch.into()),
        parameter_size: Fact::known(params.into()),
        quantization: Fact::known(quant.into()),
        disk_bytes: Fact::known((size * GIB as f64) as u64),
        vram_bytes: Fact::unknown("demo"),
        context_length: Fact::known(ctx),
        thinking: Fact::known(thinking),
        tools: Fact::known(thinking),
        path: None,
    }
}

pub fn fill(core: &Core) {
    let models = vec![
        model("llamacpp", "Qwen3-8B-Q4_K_M.gguf", "qwen3", "8.2B", "Q4_K_M", 4.7, 32768, true, true),
        model("llamacpp", "gemma-3-12b-it-Q4_K_M.gguf", "gemma3", "12B", "Q4_K_M", 6.8, 131072, false, false),
        model("llamacpp", "Mistral-Small-3.2-24B-Instruct-Q3_K_M.gguf", "llama", "24B", "Q3_K_M", 10.7, 131072, false, false),
        model("ollama", "llama3.2:3b", "llama", "3.2B", "Q4_K_M", 1.9, 131072, false, false),
        model("ollama", "deepseek-r1:14b", "qwen2", "14.8B", "Q4_K_M", 8.4, 131072, false, true),
        model("lmstudio", "phi-4-mini-instruct", "phi3", "3.8B", "Q8_0", 3.8, 131072, false, false),
    ];
    core.models.set(Loadable::Ready(ListResult { models, errors: vec![] }));
    let backends = vec![
        BackendHealth {
            backend: "llamacpp",
            reachable: true,
            version: Some("b6120".into()),
            message: Some("llama-server gefunden".into()),
            hint: None,
        },
        BackendHealth { backend: "ollama", reachable: true, version: Some("0.11.4".into()), message: None, hint: None },
        BackendHealth {
            backend: "lmstudio",
            reachable: false,
            version: None,
            message: Some("Server antwortet nicht auf 127.0.0.1:1234".into()),
            hint: Some("In LM Studio unter „Developer“ den lokalen Server starten.".into()),
        },
    ];
    core.health.set(Loadable::Ready(backends.clone()));
    let gpus = GpuReport {
        gpus: vec![Gpu {
            name: "AMD Radeon RX 7800 XT".into(),
            vendor: "amd".into(),
            source: "dxgi+pdh".into(),
            vram_total_bytes: Fact::known(16 * GIB),
            vram_used_bytes: Fact::known(6 * GIB + GIB / 3),
            shared_used_bytes: Fact::known(GIB / 5),
        }],
        note: None,
    };
    let memory = Memory { total_bytes: Fact::known(32 * GIB), available_bytes: Fact::known(19 * GIB) };
    core.report.set(Loadable::Ready(DoctorReport {
        backends,
        gpus: gpus.clone(),
        memory: memory.clone(),
        models_dir: "C:\\Users\\demo\\AppData\\Local\\ArtCraft\\models".into(),
        local_models: 3,
        shared_dirs: vec!["C:\\Users\\demo\\.lmstudio\\models".into()],
        settings_file: Some("C:\\Users\\demo\\AppData\\Roaming\\llmcraft\\config.toml".into()),
        chats_dir: "C:\\Users\\demo\\AppData\\Local\\llmcraft\\chats".into(),
        huggingface_reachable: true,
        huggingface_error: None,
        hf_token: TokenStatus { source: TokenSource::Keychain, keychain_error: None },
    }));
    core.hw.set(Some(Hardware { gpus, memory }));
}

fn metrics(tps: f64, tokens: u64, ttft: f64, total: f64) -> Metrics {
    let mut m = Metrics::unknown("demo");
    m.tokens_per_second = Fact::known(tps);
    m.completion_tokens = Fact::known(tokens);
    m.time_to_first_token_ms = Fact::known(ttft);
    m.total_ms = Fact::known(total);
    m
}

fn msg(role: Role, text: &str, reasoning: &str, m: Option<Metrics>) -> Msg {
    Msg { role, text: text.into(), reasoning: reasoning.into(), metrics: m, error: None, interrupted: false }
}

pub fn scene(view: &mut View, chat: &mut Workbench, discover: &mut Discover) {
    let which = std::env::var("LLMCRAFT_DEMO_VIEW").unwrap_or_default();
    match which.as_str() {
        "start" => *view = View::Chat,
        "welcome" => {
            *view = View::Chat;
            chat.select_model("ollama/llama3.2:3b".into());
        }
        "library" => *view = View::Library,
        "system" => *view = View::System,
        "discover" => {
            *view = View::Discover;
            discover.query = "qwen3".into();
            let hit = |id: &str, d: u64, l: u64, gated: bool| RepoHit {
                id: id.into(),
                downloads: d,
                likes: l,
                last_modified: None,
                gated: serde_json::Value::Bool(gated),
            };
            discover.results.set(Loadable::Ready(vec![
                hit("unsloth/Qwen3-8B-GGUF", 412_000, 318, false),
                hit("Qwen/Qwen3-14B-GGUF", 288_500, 402, false),
                hit("bartowski/Qwen_Qwen3-30B-A3B-GGUF", 156_200, 221, false),
                hit("lmstudio-community/Qwen3-4B-GGUF", 98_400, 87, false),
                hit("unsloth/Qwen3-32B-GGUF", 74_900, 133, false),
            ]));
            discover.downloads.set(vec![
                Download { label: "Qwen3-14B-Q4_K_M.gguf".into(), have: 5 * GIB + GIB / 2, total: 9 * GIB, state: DlState::Running },
                Download {
                    label: "gemma-3-12b-it-Q4_K_M.gguf".into(),
                    have: 7 * GIB,
                    total: 7 * GIB,
                    state: DlState::Done("llamacpp/gemma-3-12b-it-Q4_K_M".into()),
                },
            ]);
        }
        "repo" => {
            *view = View::Discover;
            let v = |q: &str, gb: f64| FileRow {
                quant: Some(q.into()),
                files: vec![format!("Qwen3-14B-{q}.gguf")],
                size_bytes: (gb * GIB as f64) as u64,
                auxiliary: None,
                fit: None,
            };
            let summary = ModelSummary {
                name: Fact::known("Qwen3 14B".into()),
                architecture: Fact::known("qwen3".into()),
                size_label: Fact::known("14B".into()),
                parameters: Fact::known(14_800_000_000),
                quantization: Fact::known("Q4_K_M".into()),
                context_length: Fact::known(40960),
                layers: Fact::known(40),
                embedding_length: Fact::known(5120),
                head_count: Fact::known(40),
                head_count_kv: Fact::known(8),
                expert_count: Fact::unknown("dicht"),
                expert_used_count: Fact::unknown("dicht"),
                kv_bytes_per_token_f16: Fact::known(163_840.0),
                has_chat_template: true,
                split_count: 1,
                license: Fact::known("apache-2.0".into()),
            };
            discover.files.set(Loadable::Ready(RepoFiles {
                repo: "unsloth/Qwen3-14B-GGUF".into(),
                summary: Some(summary),
                summary_error: None,
                context_length: llmc_engine::DEFAULT_CONTEXT,
                kv_type: KvType::default(),
                compute: llmc_commands::Compute::Gpu,
                hardware: HwSnapshot {
                    gpu: Some("AMD Radeon RX 7800 XT".into()),
                    vram_total: Fact::known(16 * GIB),
                    vram_free: Fact::known(10 * GIB),
                    ram_available: Fact::known(19 * GIB),
                },
                variants: vec![
                    v("Q2_K", 5.8),
                    v("Q3_K_M", 7.3),
                    v("Q4_K_M", 9.0),
                    v("Q5_K_M", 10.5),
                    v("Q6_K", 12.1),
                    v("Q8_0", 15.7),
                    v("BF16", 29.5),
                ],
            }));
        }
        _ => {
            *view = View::Chat;
            if which == "settings" {
                chat.side = Side::Settings;
            }
            chat.select_model("llamacpp/Qwen3-8B-Q4_K_M.gguf".into());
            chat.messages.push(msg(Role::User, "Was ist der Unterschied zwischen Q4_K_M und Q8_0?", "", None));
            chat.messages.push(msg(
                Role::Assistant,
                "Beides sind **Quantisierungen** – sie speichern die Gewichte des Modells mit weniger Bits:\n\n- **Q8_0** nutzt 8 Bit pro Gewicht. Kaum Qualitätsverlust, aber etwa doppelt so groß.\n- **Q4_K_M** nutzt im Mittel gut 4,5 Bit. Deutlich kleiner und schneller, mit leichtem Qualitätsverlust.\n\nFaustregel: Nimm die größte Variante, die vollständig in deinen Grafikspeicher passt. In LLM Craft zeigt dir `Entdecken` das für jede Datei an.",
                "Der Nutzer fragt nach zwei GGUF-Quantisierungen. Ich sollte erklären, was Bits pro Gewicht bedeuten, und eine praktische Empfehlung geben …",
                Some(metrics(48.3, 142, 310.0, 3260.0)),
            ));
            chat.messages.push(msg(Role::User, "Zeig mir, wie ich das in Rust lade.", "", None));
            chat.messages.push(msg(
                Role::Assistant,
                "Mit der Kommandozeile von LLM Craft geht es am schnellsten:\n\n```\nllmcraft-cli pull unsloth/Qwen3-8B-GGUF --quant Q4_K_M\nllmcraft-cli run llamacpp/Qwen3-8B-Q4_K_M -p \"Hallo!\"\n```\n\nIn eigenem Code sprichst du den Server über die OpenAI-kompatible Schnittstelle an.",
                "",
                Some(metrics(51.0, 76, 220.0, 1720.0)),
            ));
        }
    }
}
