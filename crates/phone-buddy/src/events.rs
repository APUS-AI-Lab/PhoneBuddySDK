//! Events streamed to the host UI while a turn runs.

use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::llm::types::Usage;

/// Everything the UI may want to render while the agent works.
/// Delivered through [`AgentObserver`] (FFI maps this to a callback).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgentEvent {
    /// Assistant text token delta.
    TextDelta { text: String },
    /// Reasoning/thinking delta (models that stream it).
    ReasoningDelta { text: String },
    /// A tool call is about to execute.
    ToolCallStart {
        call_id: String,
        name: String,
        arguments_json: String,
    },
    /// A tool call finished.
    ToolCallResult {
        call_id: String,
        name: String,
        ok: bool,
        output: String,
    },
    /// The planning tool updated the visible plan.
    PlanUpdated { items_json: String },
    /// Turn finished successfully.
    Completed {
        final_text: String,
        usage: Option<UsageSummary>,
    },
    /// Turn failed.
    Failed { message: String },
    /// The current provider failed and the engine is waiting before retrying
    /// the same provider. `provider` is a desensitized host/model label
    /// (legacy). `provider_id` is the stable join key.
    Retrying {
        provider: String,
        attempt: u32,
        max_attempts: u32,
        wait_ms: u64,
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pool_id: Option<String>,
        /// `main`, `subagent`, or `one_shot` ([`crate::llm::router::Workload`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workload: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        operation_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure_class: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// The current provider was marked degraded and the engine switched to
    /// the next endpoint. `from` / `to` are desensitized host/model labels
    /// kept during deprecation; `from_provider_id` / `to_provider_id` are
    /// the stable join keys. They never carry an API key.
    ProviderSwitched {
        from: String,
        to: String,
        reason: String,
        cooldown_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_provider_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_provider_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pool_id: Option<String>,
        /// `main`, `subagent`, or `one_shot` ([`crate::llm::router::Workload`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workload: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        operation_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure_class: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from_label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_label: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct UsageSummary {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl From<Usage> for UsageSummary {
    fn from(u: Usage) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        }
    }
}

/// Sink for [`AgentEvent`]s. Implementations must be cheap: they run on the
/// engine's worker thread.
pub trait AgentObserver: Send + Sync {
    fn on_event(&self, event: AgentEvent);
}

/// An observer that discards everything (used by tests / fire-and-forget).
pub struct NullObserver;

impl AgentObserver for NullObserver {
    fn on_event(&self, _event: AgentEvent) {}
}

/// Collects events into a Vec (tests, CLI pretty-printer).
#[derive(Default)]
pub struct RecordingObserver {
    events: Mutex<Vec<AgentEvent>>,
}

impl RecordingObserver {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn snapshot(&self) -> Vec<AgentEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl AgentObserver for RecordingObserver {
    fn on_event(&self, event: AgentEvent) {
        self.events.lock().unwrap().push(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrying_and_switched_serialize_externally_tagged() {
        let retrying = AgentEvent::Retrying {
            provider: "cf.api.fan/grok-4.6".into(),
            attempt: 2,
            max_attempts: 3,
            wait_ms: 2000,
            reason: "status=503".into(),
            provider_id: Some("legacy-primary".into()),
            pool_id: Some("main".into()),
            workload: Some("main".into()),
            operation_id: None,
            failure_class: Some("retryable_http".into()),
            label: Some("cf.api.fan/grok-4.6".into()),
        };
        let json = serde_json::to_string(&retrying).unwrap();
        assert!(json.contains("\"Retrying\""));
        assert!(json.contains("cf.api.fan/grok-4.6"));
        assert!(json.contains("legacy-primary"));
        assert!(!json.to_ascii_lowercase().contains("sk-"));

        let switched = AgentEvent::ProviderSwitched {
            from: "cf.api.fan/grok-4.6".into(),
            to: "api.openai.com/gpt-5.6".into(),
            reason: "status=503".into(),
            cooldown_ms: 120_000,
            from_provider_id: Some("legacy-primary".into()),
            to_provider_id: Some("legacy-fallback-0".into()),
            pool_id: Some("main".into()),
            workload: Some("one_shot".into()),
            operation_id: None,
            failure_class: Some("retryable_http".into()),
            from_label: Some("cf.api.fan/grok-4.6".into()),
            to_label: Some("api.openai.com/gpt-5.6".into()),
        };
        let json = serde_json::to_string(&switched).unwrap();
        assert!(json.contains("\"ProviderSwitched\""));
        assert!(json.contains("from_provider_id"));
        assert!(json.contains("legacy-fallback-0"));
        assert!(json.contains("\"workload\":\"one_shot\""));
        let legacy =
            r#"{"ProviderSwitched":{"from":"a/m","to":"b/m","reason":"x","cooldown_ms":1}}"#;
        let _legacy_back: AgentEvent = serde_json::from_str(legacy).unwrap();
        let back: AgentEvent = serde_json::from_str(&json).unwrap();
        match back {
            AgentEvent::ProviderSwitched { cooldown_ms, .. } => {
                assert_eq!(cooldown_ms, 120_000);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn core_agent_events_match_externally_tagged_json_contract() {
        let delta = serde_json::to_value(AgentEvent::TextDelta {
            text: "hello".into(),
        })
        .unwrap();
        assert_eq!(delta, serde_json::json!({"TextDelta": {"text": "hello"}}));

        let reasoning = serde_json::to_value(AgentEvent::ReasoningDelta {
            text: "step 1".into(),
        })
        .unwrap();
        assert_eq!(
            reasoning,
            serde_json::json!({"ReasoningDelta": {"text": "step 1"}})
        );

        let tool_start = serde_json::to_value(AgentEvent::ToolCallStart {
            call_id: "c1".into(),
            name: "page_sentences".into(),
            arguments_json: r#"{"indices":[0,1]}"#.into(),
        })
        .unwrap();
        assert_eq!(
            tool_start,
            serde_json::json!({
                "ToolCallStart": {
                    "call_id": "c1",
                    "name": "page_sentences",
                    "arguments_json": "{\"indices\":[0,1]}"
                }
            })
        );
        assert!(tool_start["ToolCallStart"].get("tool_name").is_none());

        let tool_result = serde_json::to_value(AgentEvent::ToolCallResult {
            call_id: "c1".into(),
            name: "page_sentences".into(),
            ok: true,
            output: "[0] First sentence.".into(),
        })
        .unwrap();
        assert_eq!(
            tool_result,
            serde_json::json!({
                "ToolCallResult": {
                    "call_id": "c1",
                    "name": "page_sentences",
                    "ok": true,
                    "output": "[0] First sentence."
                }
            })
        );

        let completed = serde_json::to_value(AgentEvent::Completed {
            final_text: "Summary ready.".into(),
            usage: Some(UsageSummary {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            }),
        })
        .unwrap();
        assert_eq!(
            completed,
            serde_json::json!({
                "Completed": {
                    "final_text": "Summary ready.",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15
                    }
                }
            })
        );
        assert!(completed["Completed"].get("text").is_none());

        let failed = serde_json::to_value(AgentEvent::Failed {
            message: "cancelled".into(),
        })
        .unwrap();
        assert_eq!(
            failed,
            serde_json::json!({"Failed": {"message": "cancelled"}})
        );
        assert!(failed["Failed"].get("kind").is_none());
    }
}
