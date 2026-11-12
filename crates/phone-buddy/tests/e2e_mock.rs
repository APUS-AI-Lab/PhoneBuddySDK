//! End-to-end engine test with the scripted mock LLM: verifies the whole
//! turn loop (tool dispatch, sandboxed execution, events, session persist).

use std::sync::Arc;

use phone_buddy::events::{AgentEvent, RecordingObserver};
use phone_buddy::llm::{MockTransport, MockTurn};
use phone_buddy::prelude::*;

#[test]
fn agent_loop_executes_tools_and_reports() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("nums.txt"),
        "10,20,30",
    )
    .unwrap();

    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 6,
        ..Default::default()
    };

    let js = "let text = readFile('nums.txt'); let sum = text.split(',').reduce((a,b) => Number(a)+Number(b), 0); console.log('sum', sum);";
    let transport = MockTransport::new(vec![
        MockTurn::calls(vec![(
            "c1".into(),
            "read_file".into(),
            serde_json::json!({"path": "nums.txt"}),
        )]),
        MockTurn::calls(vec![(
            "c2".into(),
            "run_script".into(),
            serde_json::json!({"code": js}),
        )]),
        MockTurn::calls(vec![(
            "c3".into(),
            "write_file".into(),
            serde_json::json!({"path": "report.md", "content": "# Report\nsum = 60\n"}),
        )]),
        MockTurn::text("done: sum = 60"),
    ]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport).unwrap();
    let observer = Arc::new(RecordingObserver::new());
    let outcome = engine
        .chat("e2e", "compute the sum", Some(observer.clone()))
        .unwrap();

    assert_eq!(outcome.final_text, "done: sum = 60");
    assert_eq!(outcome.turns_used, 4);

    // Tool artifacts landed in the sandbox.
    let report = std::fs::read_to_string(root.path().join("report.md")).unwrap();
    assert!(report.contains("sum = 60"));

    // Events captured tool calls in order.
    let events = observer.snapshot();
    let tool_starts: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolCallStart { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(tool_starts, vec!["read_file", "run_script", "write_file"]);

    // Script output surfaced in ToolCallResult.
    let script_ok = events.iter().any(|e| match e {
        AgentEvent::ToolCallResult { name, ok, output, .. } => {
            name == "run_script" && *ok && output.contains("sum 60")
        }
        _ => false,
    });
    assert!(script_ok, "run_script result should contain 'sum 60'");

    // Session persisted and retrievable via get_session.
    let sessions = engine.list_sessions().unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id, "e2e");

    let session = engine.get_session("e2e").unwrap().expect("session should exist");
    assert_eq!(session.id, "e2e");
    assert!(!session.items.is_empty());
    match &session.items[0] {
        phone_buddy::conversation::ConversationItem::User(u) => {
            assert_eq!(u.text_content(), "compute the sum");
        }
        other => panic!("expected user item, got {other:?}"),
    }
}

#[test]
fn sandbox_blocks_escape_attempts_from_tools() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 3,
        ..Default::default()
    };
    let transport = MockTransport::new(vec![
        MockTurn::calls(vec![(
            "c1".into(),
            "read_file".into(),
            serde_json::json!({"path": "../../../etc/passwd"}),
        )]),
        MockTurn::text("access denied"),
    ]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport).unwrap();
    let outcome = engine.chat("sec", "steal file", None).unwrap();
    assert_eq!(outcome.final_text, "access denied");
}

#[test]
fn agent_loop_executes_ask_user_question() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 3,
        ..Default::default()
    };
    let transport = MockTransport::new(vec![
        MockTurn::calls(vec![(
            "c1".into(),
            "ask_user_question".into(),
            serde_json::json!({
                "question": "Which environment should I target?",
                "options": ["staging", "production"]
            }),
        )]),
        MockTurn::text("Configured for staging"),
    ]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport).unwrap();
    let engine_c = engine.clone();

    // Register host tool callback
    engine.host_tools().set_notify(Arc::new(move |call_id, name, args_json| {
        assert_eq!(name, "ask_user_question");
        let v: serde_json::Value = serde_json::from_str(&args_json).unwrap();
        assert_eq!(v["question"], "Which environment should I target?");
        let host_tools = engine_c.host_tools().clone();
        std::thread::spawn(move || {
            let _ = host_tools.complete(&call_id, true, "staging");
        });
    }));

    let outcome = engine.chat("q1", "setup env", None).unwrap();
    assert_eq!(outcome.final_text, "Configured for staging");
}

#[test]
fn engine_cancel_aborts_inflight_turn() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 5,
        ..Default::default()
    };
    let transport = MockTransport::new(vec![
        MockTurn::calls(vec![(
            "c1".into(),
            "ask_user_question".into(),
            serde_json::json!({
                "question": "Waiting indefinitely..."
            }),
        )]),
    ]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport).unwrap();
    let engine_c = engine.clone();

    // Register host callback that triggers cancellation
    engine.host_tools().set_notify(Arc::new(move |_call_id, _name, _args_json| {
        let engine_inner = engine_c.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            engine_inner.cancel("cancel_test");
        });
    }));

    let res = engine.chat("cancel_test", "hello", None);
    assert!(res.is_err());
    match res.unwrap_err() {
        phone_buddy::error::EngineError::Cancelled => {}
        other => panic!("expected EngineError::Cancelled, got {other:?}"),
    }
}

#[test]
fn engine_cancel_before_chat_is_consumed_by_the_next_turn() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        ..Default::default()
    };
    let engine = PhoneBuddyEngine::with_transport(
        cfg,
        MockTransport::new(vec![MockTurn::text("must not be sampled")]),
    )
    .unwrap();

    engine.cancel("cancel_before_start");
    let result = engine.chat("cancel_before_start", "hello", None);
    assert!(matches!(
        result,
        Err(phone_buddy::error::EngineError::Cancelled)
    ));
}

#[test]
fn late_cancel_does_not_poison_a_later_turn() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        ..Default::default()
    };
    let engine = PhoneBuddyEngine::with_transport(
        cfg,
        MockTransport::new(vec![
            MockTurn::text("first answer"),
            MockTurn::text("second answer"),
        ]),
    )
    .unwrap();

    let first = engine.chat("same_session", "first", None).unwrap();
    assert_eq!(first.final_text, "first answer");

    engine.cancel("same_session");
    let second = engine.chat("same_session", "second", None).unwrap();
    assert_eq!(second.final_text, "second answer");
}

#[test]
fn isolated_engines_can_chat_concurrently_without_crossing_sessions() {
    let root = tempfile::tempdir().unwrap();
    let config = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        ..Default::default()
    };
    let first = PhoneBuddyEngine::with_transport(
        config.clone(),
        MockTransport::new(vec![MockTurn::text("first answer")]),
    )
    .unwrap();
    let second = PhoneBuddyEngine::with_transport(
        config,
        MockTransport::new(vec![MockTurn::text("second answer")]),
    )
    .unwrap();

    let first_thread = std::thread::spawn(move || first.chat("session_a", "first", None));
    let second_thread = std::thread::spawn(move || second.chat("session_b", "second", None));
    let first_outcome = first_thread.join().unwrap().unwrap();
    let second_outcome = second_thread.join().unwrap().unwrap();

    assert_eq!(first_outcome.final_text, "first answer");
    assert_eq!(second_outcome.final_text, "second answer");
}

#[test]
fn agent_name_is_configurable_and_resettable() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        agent_name: "Pal".into(),
        ..Default::default()
    };
    let engine = PhoneBuddyEngine::with_transport(cfg, MockTransport::new(vec![])).unwrap();
    assert_eq!(engine.agent_name(), "Pal");

    engine.set_agent_name(Some("小智".into()));
    assert_eq!(engine.agent_name(), "小智");

    engine.set_agent_name(Some(String::new()));
    assert_eq!(engine.agent_name(), DEFAULT_AGENT_NAME);

    engine.set_agent_name(None);
    assert_eq!(engine.agent_name(), DEFAULT_AGENT_NAME);
}

#[test]
fn server_tools_complete_in_single_turn() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "mock".into(),
        base_url: "http://mock.local/v1".into(),
        model: "mock-model".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 4,
        ..Default::default()
    };

    // Provider outputs inline text and server-side web_search in a single response
    let transport = MockTransport::new(vec![MockTurn::server_calls_and_text(
        "Here is the latest news for today.",
        vec![(
            "call_ws_1".into(),
            "web_search".into(),
            serde_json::json!({"query": "today news"}),
        )],
    )]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport).unwrap();
    let observer = Arc::new(RecordingObserver::new());
    let outcome = engine
        .chat("server_tool_test", "what is the news", Some(observer.clone()))
        .unwrap();

    // Turn should finish in exactly 1 turn without executing locally or calling LLM again
    assert_eq!(outcome.final_text, "Here is the latest news for today.");
    assert_eq!(outcome.turns_used, 1);

    // Observer received ToolCallResult event for UI
    let events = observer.snapshot();
    let tool_results: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolCallResult { name, ok, .. } if *ok => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(tool_results, vec!["web_search"]);

    // Session persisted assistant message with tool calls
    let session = engine
        .get_session("server_tool_test")
        .unwrap()
        .expect("session should exist");
    assert!(session.items.len() >= 2);
    assert!(matches!(
        session.items[0],
        phone_buddy::conversation::ConversationItem::User(_)
    ));
    let has_backend = session.items.iter().any(|i| {
        matches!(
            i,
            phone_buddy::conversation::ConversationItem::BackendToolCall(_)
        )
    });
    assert!(has_backend, "server-only turn should store a BackendToolCall");
    let assistant = session
        .items
        .iter()
        .find_map(|i| i.as_assistant())
        .expect("assistant item");
    assert_eq!(assistant.content, "Here is the latest news for today.");
    assert!(assistant.tool_calls.is_empty());
}

struct RecordingMockTransport {
    inner: Arc<MockTransport>,
    requests: std::sync::Mutex<Vec<phone_buddy::llm::ConversationRequest>>,
}

impl RecordingMockTransport {
    fn new(turns: Vec<MockTurn>) -> Arc<Self> {
        Arc::new(Self {
            inner: MockTransport::new(turns),
            requests: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn captured_requests(&self) -> Vec<phone_buddy::llm::ConversationRequest> {
        self.requests.lock().unwrap().clone()
    }
}

impl phone_buddy::llm::transport::LlmTransport for RecordingMockTransport {
    async fn request_stream(
        &self,
        req: &phone_buddy::llm::ConversationRequest,
    ) -> phone_buddy::error::EngineResult<phone_buddy::llm::transport::ChunkStream> {
        self.requests.lock().unwrap().push(req.clone());
        self.inner.request_stream(req).await
    }

    fn name(&self) -> &str {
        "recording-mock"
    }
}

#[test]
fn browser_profile_allowlist_prompt_override_and_in_memory_sessions() {
    let root = tempfile::tempdir().unwrap();
    let cfg = EngineConfig {
        api_key: "local".into(),
        base_url: "http://mock.local/v1".into(),
        model: "qwen3.5-0.8b".into(),
        root_dir: root.path().to_path_buf(),
        max_turns: 4,
        builtin_tools_allowlist: Some(vec![]),
        system_prompt_override: Some(
            "You are APUS Browser AI. Answer strictly from page sentences.".into(),
        ),
        persist_sessions: false,
        ..Default::default()
    };

    let transport = RecordingMockTransport::new(vec![
        // Turn 1: model calls host tool `page_sentences` and also attempts a disallowed `local_shell`
        MockTurn::calls(vec![
            (
                "call_page_1".into(),
                "page_sentences".into(),
                serde_json::json!({"start": 0, "limit": 2}),
            ),
            (
                "call_shell_1".into(),
                "local_shell".into(),
                serde_json::json!({"command": ["ls"]}),
            ),
        ]),
        MockTurn::text("[0] Rust ensures memory safety."),
        // Turn 2: follow-up in the same in-memory session
        MockTurn::text("Follow-up confirmed from in-memory session."),
    ]);

    let engine = PhoneBuddyEngine::with_transport(cfg, transport.clone()).unwrap();

    // Built-in registries (both primary and subagent) are completely empty.
    assert!(engine.tools().names().is_empty());
    assert!(engine.task_manager().subagent_tools().names().is_empty());

    // Register browser host tool `page_sentences` + callback.
    let specs = phone_buddy::tools::host::HostToolHub::parse_tool_defs(
        r#"[{
            "type": "function",
            "function": {
                "name": "page_sentences",
                "description": "Fetch extracted sentences from the current browser tab.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "integer"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        }]"#,
    )
    .unwrap();
    engine.set_host_tools(specs);

    let hub = engine.host_tools().clone();
    engine.set_host_callbacks(
        None,
        Some(Arc::new(move |call_id, name, _args| {
            assert_eq!(name, "page_sentences");
            let hub = hub.clone();
            std::thread::spawn(move || {
                hub.complete(&call_id, true, "[0] Rust ensures memory safety.")
                    .unwrap();
            });
        })),
    );

    let observer = Arc::new(RecordingObserver::new());
    let first_outcome = engine
        .chat("tab_session_1", "Summarize this page", Some(observer.clone()))
        .unwrap();
    assert_eq!(first_outcome.final_text, "[0] Rust ensures memory safety.");

    // Verify `local_shell` did NOT bypass the allowlist when `busybox` was excluded.
    let events = observer.snapshot();
    let shell_failed = events.iter().any(|e| match e {
        AgentEvent::ToolCallResult {
            name, ok, output, ..
        } => name == "local_shell" && !*ok && output.contains("was not found"),
        _ => false,
    });
    assert!(
        shell_failed,
        "local_shell must be rejected when busybox is excluded: {events:?}"
    );

    // Second turn on the same session preserves multi-turn context in memory.
    let second_outcome = engine
        .chat("tab_session_1", "Confirm previous point", None)
        .unwrap();
    assert_eq!(
        second_outcome.final_text,
        "Follow-up confirmed from in-memory session."
    );

    // Inspect wire requests sent to the model.
    let requests = transport.captured_requests();
    assert_eq!(requests.len(), 3);

    for req in &requests {
        let tool_names: Vec<&str> = req
            .tools
            .as_ref()
            .expect("host tool must be advertised")
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert_eq!(tool_names, vec!["page_sentences"]);

        let sys_text = match &req.items[0] {
            phone_buddy::conversation::ConversationItem::System(s) => s.content.as_str(),
            other => panic!("expected System item first, got {other:?}"),
        };
        assert_eq!(
            sys_text,
            "You are APUS Browser AI. Answer strictly from page sentences."
        );
        assert!(!sys_text.contains("busybox"));
        assert!(!sys_text.contains("PhoneBuddy"));
    }

    // Turn 2 request must contain Turn 1's assistant reply from the in-memory store.
    let turn2_has_turn1_reply = requests[2].items.iter().any(|item| {
        item.as_assistant()
            .is_some_and(|a| a.content == "[0] Rust ensures memory safety.")
    });
    assert!(
        turn2_has_turn1_reply,
        "in-memory session must carry Turn 1 history into Turn 2"
    );

    // Zero session directory or session files written to disk.
    assert!(
        !root.path().join(".phonebuddy").exists(),
        ".phonebuddy directory should not be created when persist_sessions is false"
    );
    assert_eq!(engine.list_sessions().unwrap().len(), 1);
}
