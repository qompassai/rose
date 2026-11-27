//! Round-trip proofs for the EXPERIMENTAL WebTransport adapter:
//! (a) unary calls, (b) streaming generation completing,
//! (c) mid-stream cancel honoured, (d) datagram ping exchanged —
//! plus the transport-identity gate: outputs over WebTransport
//! are byte-identical to the same calls made directly against
//! the core (transport changes delivery, never semantics).

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use prost::Message as _;
use tokio::sync::mpsc;
use wtransport::Identity;

use rose_route5_webtransport::adapter::{self, method, AdapterConfig};
use rose_route5_webtransport::client::WtClient;
use rose_route5_webtransport::core::Core;
use rose_route5_webtransport::fake::FakeCore;
use rose_route5_webtransport::pb::{
    ChatMessage, ChatRequest, GetVersionRequest, ListModelsRequest, Role, SamplingOptions,
    ShowModelRequest,
};

async fn start() -> (Arc<FakeCore>, u16, tokio::task::JoinHandle<()>) {
    let core = Arc::new(FakeCore::new());
    let identity = Identity::self_signed(["localhost", "127.0.0.1"]).expect("identity");
    let (port, handle) =
        adapter::serve(core.clone(), AdapterConfig { port: 0, identity }).expect("bind adapter");
    (core, port, handle)
}

fn chat_request(max_tokens: i32) -> ChatRequest {
    ChatRequest {
        model: "seat-alpha".to_string(),
        messages: vec![ChatMessage {
            role: Role::User as i32,
            content: "hello route 5".to_string(),
            ..Default::default()
        }],
        options: Some(SamplingOptions {
            max_tokens: Some(max_tokens),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Run a chat directly against the core and collect the raw
/// prost bytes of every chunk, in order.
async fn direct_chat_bytes(core: &FakeCore, req: &ChatRequest) -> Vec<u8> {
    let (tx, mut rx) = mpsc::channel(64);
    let run = core.chat(req.clone(), Arc::new(AtomicBool::new(false)), tx);
    let mut out = Vec::new();
    let collect = async {
        while let Some(chunk) = rx.recv().await {
            out.extend_from_slice(&chunk.encode_to_vec());
        }
        out
    };
    let (res, bytes) = tokio::join!(run, collect);
    res.expect("direct chat run");
    bytes
}

#[tokio::test]
async fn unary_calls_and_transport_identity() {
    let (core, port, _server) = start().await;
    let client = WtClient::connect(port).await.expect("connect");

    // (a) unary: ListModels over WebTransport == direct core bytes.
    let direct = core
        .list_models(ListModelsRequest {})
        .await
        .expect("direct list_models")
        .encode_to_vec();
    let over_wire = client
        .unary(method::LIST_MODELS, &ListModelsRequest {}.encode_to_vec())
        .await
        .expect("wire list_models");
    assert_eq!(direct, over_wire.as_ref(), "ListModels bytes differ");

    // (a) unary: GetVersion over WebTransport == direct core bytes.
    let direct = core
        .get_version(GetVersionRequest {})
        .await
        .expect("direct get_version")
        .encode_to_vec();
    let over_wire = client
        .unary(method::GET_VERSION, &GetVersionRequest {}.encode_to_vec())
        .await
        .expect("wire get_version");
    assert_eq!(direct, over_wire.as_ref(), "GetVersion bytes differ");

    // Error mapping: unknown seat crosses as NOT_FOUND, never UNKNOWN.
    let err = client
        .unary(
            method::SHOW_MODEL,
            &ShowModelRequest {
                name: "seat-nope".to_string(),
            }
            .encode_to_vec(),
        )
        .await
        .expect_err("unknown seat must error");
    assert!(
        err.to_string().contains("NOT_FOUND"),
        "error must carry NOT_FOUND, got: {err}"
    );
}

#[tokio::test]
async fn streaming_generation_completes_and_matches_core() {
    let (core, port, _server) = start().await;
    let client = WtClient::connect(port).await.expect("connect");
    let req = chat_request(8);

    // (b) streaming generation over WebTransport, to completion.
    let (_send, mut recv) = client
        .open_rpc(method::CHAT, &req.encode_to_vec())
        .await
        .expect("open chat stream");
    let mut wire_bytes = Vec::new();
    let mut chunks = 0usize;
    while let Some(payload) = WtClient::next_chunk(&mut recv).await.expect("read chunk") {
        wire_bytes.extend_from_slice(&payload);
        chunks += 1;
    }
    assert_eq!(chunks, 8, "expected 8 chunks, got {chunks}");

    // Transport identity: byte-identical to the direct core run.
    let direct_bytes = direct_chat_bytes(&core, &req).await;
    assert_eq!(direct_bytes, wire_bytes, "streamed bytes differ");
}

#[tokio::test]
async fn mid_stream_cancel_is_honoured() {
    let (core, port, _server) = start().await;
    let client = WtClient::connect(port).await.expect("connect");
    // 200 chunks x 15 ms = ~3 s uncancelled; cancel after 2 chunks.
    let req = chat_request(200);
    let (mut send, mut recv) = client
        .open_rpc(method::CHAT, &req.encode_to_vec())
        .await
        .expect("open chat stream");
    for _ in 0..2 {
        WtClient::next_chunk(&mut recv)
            .await
            .expect("read chunk")
            .expect("chunk present");
    }

    // (c) cancel: reset the stream, then watch the core stop.
    WtClient::cancel_stream(&mut send, recv);
    tokio::time::sleep(Duration::from_millis(800)).await;
    let stats = core.chat_stats();
    assert!(stats.cancelled, "core never observed the cancel: {stats:?}");
    assert!(
        stats.produced < 100,
        "generation did not stop early: produced {} of 200",
        stats.produced
    );
}

#[tokio::test]
async fn datagram_ping_is_exchanged() {
    let (_core, port, _server) = start().await;
    let client = WtClient::connect(port).await.expect("connect");
    let connection = client.connection().clone();

    // (d) datagrams carry non-semantic traffic only: ping -> pong.
    connection
        .send_datagram(b"ping:wt-proof-1".as_slice())
        .expect("send datagram");
    let reply = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dgram = connection.receive_datagram().await.expect("datagram");
            if dgram.payload().as_ref() == b"pong:wt-proof-1" {
                return;
            }
        }
    })
    .await;
    assert!(reply.is_ok(), "no pong datagram within 5 s");
}
