//! The MCP tools, called by an MCP client over an in-memory pipe, driving a
//! console that counts in AX for ever (a small real-mode program in flash)
//! through a debug server on its own thread.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

use rmcp::{
    ServiceExt,
    model::CallToolRequestParams,
    service::{RoleClient, RunningService},
};
use serde_json::{Value, json};
use xbox_debug_server::{Machine, Session};
use xbox_mcp::XboxTools;
use xbox_system::{Machine as Console, Xbox};

const FLASH: usize = 256 << 10;

struct Emulator {
    addr: String,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Emulator {
    fn start() -> Self {
        let mut flash = vec![0xF4; FLASH];
        // mov ax, 0; inc ax; inc ax; jmp $-2
        let code = [0xb8, 0x00, 0x00, 0x40, 0x40, 0xeb, 0xfc];
        flash[FLASH - 0x1_0000..][..code.len()].copy_from_slice(&code);
        flash[FLASH - 16..][..2].copy_from_slice(&[0xeb, 0x0e]); // to IP 0
        let machine = Machine::new(Xbox::new(Console::new(64, flash, None)));
        let mut session = Session::start("127.0.0.1:0".parse().unwrap(), machine).unwrap();
        let addr = session.server.local_addr().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                session.tick();
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        Self { addr, stop, thread: Some(thread) }
    }
}

impl Drop for Emulator {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

async fn client(addr: &str, readonly: bool) -> RunningService<RoleClient, ()> {
    let (server_io, client_io) = tokio::io::duplex(1 << 20);
    let tools = XboxTools::new(addr, readonly).unwrap();
    tokio::spawn(async move {
        let running = tools.serve(server_io).await.unwrap();
        let _ = running.waiting().await;
    });
    ().serve(client_io).await.unwrap()
}

/// Calls `tool`; returns its text and whether it reported an error.
async fn call(client: &RunningService<RoleClient, ()>, tool: &str, args: Value) -> (String, bool) {
    let Value::Object(args) = args else { panic!("arguments are an object") };
    let result = client
        .call_tool(CallToolRequestParams::new(tool.to_owned()).with_arguments(args))
        .await
        .unwrap();
    let text = result.content.iter().filter_map(|c| c.as_text()).map(|t| t.text.clone()).collect();
    (text, result.is_error == Some(true))
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_drive_the_emulator() {
    let emulator = Emulator::start();
    let client = client(&emulator.addr, false).await;

    let (status, _) = call(&client, "xbox_status", json!({})).await;
    assert!(status.starts_with("running"), "{status}");
    let (description, _) = call(&client, "xbox_describe", json!({})).await;
    assert!(
        description.contains("cpu x86") && description.contains("cheat formats: xbox-raw"),
        "{description}"
    );

    // Stop on the second inc, then look around.
    let (text, error) =
        call(&client, "xbox_set_breakpoint", json!({ "address": "0xFFFF0004" })).await;
    assert!(!error && text.contains("breakpoint at ffff0004 (x86)"), "{text}");
    let (stop, _) = call(&client, "xbox_wait_for_pause", json!({})).await;
    assert!(stop.contains("breakpoint") && stop.contains("pc ffff0004"), "{stop}");
    let (registers, _) = call(&client, "xbox_registers", json!({})).await;
    assert!(registers.contains("eip 00000004") && registers.contains("cs f000"), "{registers}");
    let (all, _) = call(&client, "xbox_registers", json!({ "all": true })).await;
    assert!(all.contains("xmm7 ") && all.contains("st0 "), "{all}");
    let (listing, _) = call(&client, "xbox_disassemble", json!({ "count": 2 })).await;
    assert!(listing.starts_with("ffff0004: 40"), "{listing}");
    assert!(listing.contains("inc ax"), "{listing}");
    let (list, _) = call(&client, "xbox_list_breakpoints", json!({})).await;
    assert!(list.contains("1 hits"), "{list}");
    let id = list.split_whitespace().next().unwrap().to_string();
    call(&client, "xbox_remove_breakpoint", json!({ "id": id.parse::<u64>().unwrap() })).await;

    let (text, error) = call(
        &client,
        "xbox_set_breakpoint",
        json!({ "address": "0xFFFF0003", "condition": "eax == " }),
    )
    .await;
    assert!(error && text.contains("InvalidArgument"), "{text}");
    let (text, error) =
        call(&client, "xbox_set_watchpoint", json!({ "address": "0x500", "access": "write" }))
            .await;
    assert!(!error && text.contains("write watchpoint on 00000500+4"), "{text}");
    let id = text.split_whitespace().next().unwrap().parse::<u64>().unwrap();
    call(&client, "xbox_remove_breakpoint", json!({ "id": id })).await;

    let (stack, error) = call(&client, "xbox_call_stack", json!({})).await;
    assert!(!error && stack.starts_with("#0 pc ffff0004"), "{stack}");
    let (step, _) = call(&client, "xbox_step", json!({ "count": 2 })).await;
    assert!(step.starts_with("x86 stepped"), "{step}");
    let (found, _) = call(
        &client,
        "xbox_search_code",
        json!({ "pattern": "inc ax", "address": "0xFFFF0000", "length": "7" }),
    )
    .await;
    assert_eq!(found, "ffff0003\nffff0004");

    // Memory through one space and back through another (real mode:
    // linear and physical are the same).
    let (text, error) = call(
        &client,
        "xbox_write_memory",
        json!({ "space": "ram", "address": "0x2000", "hex": "39 30 00 00" }),
    )
    .await;
    assert!(!error, "{text}");
    let (dump, _) =
        call(&client, "xbox_read_memory", json!({ "address": "0x2000", "length": 4 })).await;
    assert!(dump.starts_with("00002000: 39 30 00 00"), "{dump}");

    // A search for it, and a cheat that changes it.
    let (text, _) = call(
        &client,
        "xbox_search_start",
        json!({ "space": "ram", "address": "0", "length": "0x10000", "value": "12345" }),
    )
    .await;
    assert_eq!(text, "1 results after 1 scans");
    let (text, error) =
        call(&client, "xbox_add_cheat", json!({ "name": "bad", "code": "F0000000 00000000" }))
            .await;
    assert!(error && text.contains("line 1: no code type F"), "{text}");
    let (text, error) = call(
        &client,
        "xbox_add_cheat",
        json!({ "name": "lives", "code": "Lives\n20002000 00000063" }),
    )
    .await;
    assert!(!error, "{text}");
    call(&client, "xbox_frame_advance", json!({})).await;
    let (text, _) = call(&client, "xbox_search_next", json!({ "comparison": "changed" })).await;
    assert_eq!(text, "1 results after 2 scans");
    let (results, _) = call(&client, "xbox_search_results", json!({})).await;
    // "was": the value at the last scan, which saw the cheat already.
    assert!(results.starts_with("00002000: 00000063 (was 00000063)"), "{results}");
    let (cheats, _) = call(&client, "xbox_cheats", json!({})).await;
    assert!(cheats.starts_with("lives (on):"), "{cheats}");
    let (text, _) =
        call(&client, "xbox_enable_cheat", json!({ "id": "lives", "enabled": false })).await;
    assert_eq!(text, "cheat \"lives\" off");

    // A save state brings the memory back.
    let (text, error) = call(&client, "xbox_save_state", json!({ "slot": 3 })).await;
    assert!(!error && text.starts_with("saved slot 3 ("), "{text}");
    call(&client, "xbox_write_memory", json!({ "space": "ram", "address": "0x2000", "hex": "00" }))
        .await;
    let (text, error) = call(&client, "xbox_load_state", json!({ "slot": 3 })).await;
    assert!(!error && text == "loaded slot 3", "{text}");
    let (dump, _) =
        call(&client, "xbox_read_memory", json!({ "address": "0x2000", "length": 4 })).await;
    assert!(dump.starts_with("00002000: 63 00 00 00"), "{dump}");
    let (text, _) = call(&client, "xbox_states", json!({})).await;
    assert!(text.starts_with("slot 3: "), "{text}");
    let (text, error) = call(&client, "xbox_load_state", json!({ "slot": 4 })).await;
    assert!(error && text.contains("empty"), "{text}");
    let (text, error) = call(&client, "xbox_save_state", json!({ "slot": 1, "path": "x" })).await;
    assert!(error && text.contains("not both"), "{text}");

    let (text, error) = call(
        &client,
        "xbox_trace_start",
        json!({ "kind": "execution", "address": "0xFFFF0003", "length": 4, "limit": 10 }),
    )
    .await;
    assert!(!error, "{text}");
    let id = text.split_whitespace().nth(1).unwrap().to_string();
    call(&client, "xbox_frame_advance", json!({})).await;
    let (text, _) = call(&client, "xbox_trace_stop", json!({ "id": id })).await;
    assert!(text.ends_with("10 records"), "{text}");
    let (records, _) = call(&client, "xbox_trace_records", json!({ "id": id, "limit": 2 })).await;
    assert!(records.starts_with("#0 frame") && records.contains("pc ffff000"), "{records}");
    let (modules, _) = call(&client, "xbox_modules", json!({})).await;
    assert_eq!(modules, "no modules yet");

    let (threads, _) = call(&client, "xbox_threads", json!({})).await;
    assert!(threads.starts_with("no threads"), "{threads}");
    let (shot, error) = call(&client, "xbox_screenshot", json!({})).await;
    assert!(error && shot.contains("display"), "{shot}");
}

#[tokio::test(flavor = "multi_thread")]
async fn readonly_leaves_out_the_tools_that_change_the_game() {
    let emulator = Emulator::start();
    let client = client(&emulator.addr, true).await;
    let tools = client.list_all_tools().await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    assert!(names.contains(&"xbox_read_memory") && names.contains(&"xbox_pause"));
    for write in [
        "xbox_write_memory",
        "xbox_set_register",
        "xbox_press",
        "xbox_add_cheat",
        "xbox_load_state",
    ] {
        assert!(!names.contains(&write), "{write}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_absent_server_is_explained() {
    // Nothing listens on port 9 of the loopback.
    let client = client("127.0.0.1:9", false).await;
    let (text, error) = call(&client, "xbox_status", json!({})).await;
    assert!(error && text.contains("--debug-server"), "{text}");
}
