//! `models.embed`: Vektoren für Texte, z. B. als Grundlage einer Suche (RAG).

use crate::{command, schema, CmdError, Ctx, Effect, ErrorKind};
use llmc_core::{GpuMode, LoadOptions};
use llmc_engine::{EmbedError, EmbedMetrics, EmbedRequest};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedArgs {
    /// `backend/id` oder ein eindeutiger Name eines Embedding-Modells.
    pub model: String,
    /// Ein Vektor je Text, in dieser Reihenfolge.
    pub input: Vec<String>,
    /// Kontextlänge in Tokens (wirkt beim Laden; begrenzt die Textlänge).
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: GpuMode,
    /// Haltedauer des Modells in Sekunden nach der Anfrage.
    #[serde(default)]
    pub keep_alive: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbedResult {
    /// Aufgelöster Name, `backend/id`.
    pub model: String,
    pub dimensions: usize,
    pub vectors: Vec<Vec<f32>>,
    pub metrics: EmbedMetrics,
    pub notes: Vec<String>,
}

pub async fn embed(ctx: &Ctx, args: EmbedArgs) -> Result<EmbedResult, CmdError> {
    if args.input.is_empty() {
        return Err(CmdError::invalid("input ist leer: mindestens einen Text angeben"));
    }
    if args.context_length.is_some_and(|c| !(16..=1_048_576).contains(&c)) {
        return Err(CmdError::invalid("context_length muss zwischen 16 und 1048576 liegen"));
    }
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let req = EmbedRequest {
        model: model.id.clone(),
        input: args.input,
        load: LoadOptions { context_length: args.context_length, gpu: args.gpu, keep_alive: args.keep_alive },
    };
    let out = ctx.engine.embed(&model, req).await.map_err(|e| match e {
        EmbedError::Unsupported(m) => CmdError::new(ErrorKind::Unsupported, m),
        EmbedError::Failed(m) => CmdError::failed(m),
    })?;
    Ok(EmbedResult {
        model: model.full_name(),
        dimensions: out.dimensions,
        vectors: out.vectors,
        metrics: out.metrics,
        notes: out.notes,
    })
}

command!(
    Cmd,
    "models.embed",
    "Embeddings",
    "Berechnet mit einem Embedding-Modell einen Vektor je Text (Grundlage für Suche und RAG). Lädt das Modell bei Bedarf. Chat-Modelle und Modelle, die das Backend nicht rechnen kann, werden mit Grund abgelehnt. Gibt Vektoren, Breite und Messwerte (Tokens, Zeit, Pooling, Normierung) zurück.",
    Effect::Load,
    schema::object(
        json!({
            "model": schema::string("backend/id oder eindeutiger Name eines Embedding-Modells, siehe models.list (embedding)"),
            "input": {
                "type": "array",
                "description": "Texte; ein Vektor je Text",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": llmc_engine::MAX_EMBED_INPUTS,
            },
            "context_length": schema::integer("Kontextlänge in Tokens (wirkt beim Laden)", 16, 1_048_576),
            "gpu": schema::one_of("GPU-Anteil", &["auto", "max", "off"]),
            "keep_alive": schema::integer("Haltedauer des Modells in Sekunden nach der Anfrage (0 = gleich entladen)", 0, llmc_core::MAX_KEEP_ALIVE_SECS as u64),
        }),
        &["model", "input"]
    ),
    embed
);

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn empty_input_is_rejected_before_resolving() {
        let ctx = Ctx::with_defaults();
        let e = embed(&ctx, EmbedArgs { model: "gibt-es-nicht".into(), ..Default::default() }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
        let e = embed(&ctx, EmbedArgs { model: "x".into(), input: vec!["a".into()], context_length: Some(1), ..Default::default() })
            .await
            .unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }
}
