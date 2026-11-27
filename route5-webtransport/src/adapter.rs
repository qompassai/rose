//! The WebTransport server adapter: one registration against the
//! core, mirroring the tonic adapter's shape (GRPC-SPEC.md §3.1).
//! EXPERIMENTAL pilot door — see the crate docs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use prost::Message as _;
use tokio::sync::mpsc;
use wtransport::{Connection, Endpoint, Identity, ServerConfig};

use crate::core::{Core, CoreError};
use crate::framing::{read_frame, write_frame, FrameError, TAG_ERROR, TAG_MESSAGE};
use crate::pb::{ChatRequest, GetVersionRequest, ListModelsRequest, ShowModelRequest};

/// Method paths, gRPC-shaped, carried in frame 0 of each stream.
pub mod method {
    pub const LIST_MODELS: &str = "/rose.core.v1.ModelService/ListModels";
    pub const SHOW_MODEL: &str = "/rose.core.v1.ModelService/ShowModel";
    pub const GET_VERSION: &str = "/rose.core.v1.ModelService/GetVersion";
    pub const CHAT: &str = "/rose.core.v1.ChatService/Chat";
}

/// Adapter bind configuration.
pub struct AdapterConfig {
    /// UDP port to bind; 0 asks the OS for an ephemeral port.
    pub port: u16,
    /// TLS identity (self-signed for loopback pilot use).
    pub identity: Identity,
}

/// Bind the adapter and spawn its accept loop.
///
/// Returns the bound port and the accept-loop handle. The loop
/// runs until the handle is aborted or the endpoint drops.
pub fn serve<C: Core>(
    core: Arc<C>,
    config: AdapterConfig,
) -> std::io::Result<(u16, tokio::task::JoinHandle<()>)> {
    let server_config = ServerConfig::builder()
        .with_bind_default(config.port)
        .with_identity(config.identity)
        .keep_alive_interval(Some(std::time::Duration::from_secs(5)))
        .build();
    let endpoint = Endpoint::server(server_config)?;
    let port = endpoint.local_addr()?.port();
    let handle = tokio::spawn(async move {
        loop {
            let incoming = endpoint.accept().await;
            let core = core.clone();
            tokio::spawn(async move {
                let Ok(session_request) = incoming.await else {
                    return;
                };
                let Ok(connection) = session_request.accept().await else {
                    return;
                };
                handle_connection(core, connection).await;
            });
        }
    });
    Ok((port, handle))
}

/// One WebTransport session per client: datagram pings and RPC
/// streams are served concurrently for the session's lifetime.
async fn handle_connection<C: Core>(core: Arc<C>, connection: Connection) {
    let dgram_connection = connection.clone();
    let dgram_task = tokio::spawn(async move {
        // Datagrams are non-semantic only: a "ping:<nonce>" is
        // answered "pong:<nonce>"; anything else is ignored.
        // Tokens never ride datagrams.
        loop {
            let Ok(dgram) = dgram_connection.receive_datagram().await else {
                return;
            };
            let payload = dgram.payload();
            if let Some(nonce) = payload.strip_prefix(b"ping:") {
                let mut reply = b"pong:".to_vec();
                reply.extend_from_slice(nonce);
                let _ = dgram_connection.send_datagram(reply);
            }
        }
    });

    loop {
        let Ok((send, recv)) = connection.accept_bi().await else {
            break;
        };
        let core = core.clone();
        tokio::spawn(async move {
            let (mut send, mut recv) = (send, recv);
            let _ = handle_rpc(core, &mut send, &mut recv).await;
        });
    }
    dgram_task.abort();
}

/// Serve one RPC on one bidirectional stream.
async fn handle_rpc<C: Core>(
    core: Arc<C>,
    send: &mut wtransport::stream::SendStream,
    recv: &mut wtransport::stream::RecvStream,
) -> Result<(), FrameError> {
    let Some(header) = read_frame(recv).await? else {
        return Ok(());
    };
    let method = String::from_utf8_lossy(&header).into_owned();
    let Some(request_bytes) = read_frame(recv).await? else {
        return Ok(());
    };

    match method.as_str() {
        method::LIST_MODELS => {
            let req = decode::<ListModelsRequest>(&request_bytes);
            respond_unary(send, req.map(|r| core.list_models(r))).await
        }
        method::SHOW_MODEL => {
            let req = decode::<ShowModelRequest>(&request_bytes);
            respond_unary(send, req.map(|r| core.show_model(r))).await
        }
        method::GET_VERSION => {
            let req = decode::<GetVersionRequest>(&request_bytes);
            respond_unary(send, req.map(|r| core.get_version(r))).await
        }
        method::CHAT => {
            let req = match decode::<ChatRequest>(&request_bytes) {
                Ok(r) => r,
                Err(e) => return write_error(send, &e).await,
            };
            respond_chat(core, req, send).await
        }
        other => {
            write_error(
                send,
                &CoreError::NotFound(format!("unknown method: {other}")),
            )
            .await
        }
    }
}

fn decode<M: prost::Message + Default>(bytes: &[u8]) -> Result<M, CoreError> {
    M::decode(bytes).map_err(|e| CoreError::InvalidArgument(format!("decode: {e}")))
}

/// Await a unary core call and write its single response frame.
async fn respond_unary<M, F>(
    send: &mut wtransport::stream::SendStream,
    call: Result<F, CoreError>,
) -> Result<(), FrameError>
where
    M: prost::Message,
    F: std::future::Future<Output = Result<M, CoreError>>,
{
    let fut = match call {
        Ok(f) => f,
        Err(e) => return write_error(send, &e).await,
    };
    match fut.await {
        Ok(msg) => write_tagged(send, TAG_MESSAGE, &msg.encode_to_vec()).await,
        Err(e) => write_error(send, &e).await,
    }
}

/// Stream a chat generation. A failed write means the client
/// reset or dropped the stream: set the cancel flag and stop —
/// the WebTransport mapping of GRPC-SPEC.md §3.3.
async fn respond_chat<C: Core>(
    core: Arc<C>,
    req: ChatRequest,
    send: &mut wtransport::stream::SendStream,
) -> Result<(), FrameError> {
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = mpsc::channel(32);
    let core_task = tokio::spawn({
        let cancel = cancel.clone();
        async move { core.chat(req, cancel, tx).await }
    });

    let mut stream_error = false;
    while let Some(chunk) = rx.recv().await {
        let mut frame = vec![TAG_MESSAGE];
        frame.extend_from_slice(&chunk.encode_to_vec());
        if write_frame(send, &frame).await.is_err() {
            stream_error = true;
            break;
        }
    }

    if stream_error {
        cancel.store(true, Ordering::SeqCst);
        // Give the core a bounded moment to observe the flag and
        // stop at a token boundary; then detach either way.
        let _ = tokio::time::timeout(std::time::Duration::from_millis(500), core_task).await;
        return Ok(());
    }

    match core_task.await {
        Ok(Ok(())) => {
            let _ = send.finish().await;
            Ok(())
        }
        Ok(Err(e)) => write_error(send, &e).await,
        Err(join) => write_error(send, &CoreError::Internal(format!("core task: {join}"))).await,
    }
}

/// Write one tagged response frame and finish the send stream.
async fn write_tagged(
    send: &mut wtransport::stream::SendStream,
    tag: u8,
    payload: &[u8],
) -> Result<(), FrameError> {
    let mut frame = vec![tag];
    frame.extend_from_slice(payload);
    write_frame(send, &frame).await?;
    let _ = send.finish().await;
    Ok(())
}

/// Write an error frame ("CODE: message") and finish.
async fn write_error(
    send: &mut wtransport::stream::SendStream,
    err: &CoreError,
) -> Result<(), FrameError> {
    write_tagged(
        send,
        TAG_ERROR,
        format!("{}: {}", err.code(), err.message()).as_bytes(),
    )
    .await
}
