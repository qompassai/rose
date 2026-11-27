//! Reference client for the WebTransport adapter, used by the
//! round-trip proofs. EXPERIMENTAL, like the adapter itself.
//!
//! The certificate handling here (no validation) is for the
//! loopback pilot with a self-signed server identity only.

use bytes::Bytes;
use wtransport::stream::{RecvStream, SendStream};
use wtransport::{ClientConfig, Connection, Endpoint, VarInt};

use crate::framing::{read_frame, write_frame, FrameError, TAG_ERROR, TAG_MESSAGE};

/// Errors surfaced by the reference client.
#[derive(Debug)]
pub enum ClientError {
    Frame(FrameError),
    Transport(String),
    /// The server returned an error frame: "CODE: message".
    Server(String),
    Decode(prost::DecodeError),
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClientError::Frame(e) => write!(f, "frame: {e}"),
            ClientError::Transport(m) => write!(f, "transport: {m}"),
            ClientError::Server(m) => write!(f, "server error: {m}"),
            ClientError::Decode(e) => write!(f, "decode: {e}"),
        }
    }
}

impl std::error::Error for ClientError {}

impl From<FrameError> for ClientError {
    fn from(e: FrameError) -> Self {
        ClientError::Frame(e)
    }
}

type Result<T> = std::result::Result<T, ClientError>;

/// A connected WebTransport session to the adapter.
pub struct WtClient {
    connection: Connection,
}

impl WtClient {
    /// Connect to `https://127.0.0.1:<port>/` without certificate
    /// validation (loopback pilot, self-signed server identity).
    pub async fn connect(port: u16) -> Result<Self> {
        let config = ClientConfig::builder()
            .with_bind_default()
            .with_no_cert_validation()
            .build();
        let endpoint =
            Endpoint::client(config).map_err(|e| ClientError::Transport(e.to_string()))?;
        let connection = endpoint
            .connect(format!("https://127.0.0.1:{port}/"))
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        Ok(Self { connection })
    }

    /// The underlying connection (datagrams, low-level streams).
    pub fn connection(&self) -> &Connection {
        &self.connection
    }

    /// Open an RPC stream and write the header + request frames.
    pub async fn open_rpc(&self, method: &str, request: &[u8]) -> Result<(SendStream, RecvStream)> {
        let opening = self
            .connection
            .open_bi()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        let (mut send, recv) = opening
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        write_frame(&mut send, method.as_bytes()).await?;
        write_frame(&mut send, request).await?;
        Ok((send, recv))
    }

    /// Perform a unary RPC and return the raw response payload
    /// (prost bytes, tag stripped).
    pub async fn unary(&self, method: &str, request: &[u8]) -> Result<Bytes> {
        let (_send, mut recv) = self.open_rpc(method, request).await?;
        let frame = read_frame(&mut recv)
            .await?
            .ok_or_else(|| ClientError::Transport("no response frame".to_string()))?;
        unwrap_tagged(&frame)
    }

    /// Read the next response payload from a streaming RPC.
    pub async fn next_chunk(recv: &mut RecvStream) -> Result<Option<Bytes>> {
        match read_frame(recv).await? {
            None => Ok(None),
            Some(frame) => Ok(Some(unwrap_tagged(&frame)?)),
        }
    }

    /// Cancel a streaming RPC: reset the send stream and drop the
    /// receive stream. The server maps this to generation
    /// cancellation (GRPC-SPEC.md §3.3).
    pub fn cancel_stream(send: &mut SendStream, recv: RecvStream) {
        let _ = send.reset(VarInt::from_u32(0));
        drop(recv);
    }

    /// Decode a unary response payload into a message.
    pub fn decode<M: prost::Message + Default>(payload: &[u8]) -> Result<M> {
        M::decode(payload).map_err(ClientError::Decode)
    }
}

/// Strip the tag byte off a response frame, mapping error frames.
fn unwrap_tagged(frame: &[u8]) -> Result<Bytes> {
    match frame.split_first() {
        Some((&TAG_MESSAGE, payload)) => Ok(Bytes::copy_from_slice(payload)),
        Some((&TAG_ERROR, payload)) => Err(ClientError::Server(
            String::from_utf8_lossy(payload).into_owned(),
        )),
        _ => Err(ClientError::Transport(
            "malformed response frame".to_string(),
        )),
    }
}
