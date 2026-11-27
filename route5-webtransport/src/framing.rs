//! Length-prefixed framing over a WebTransport bidirectional
//! stream: u32 big-endian length + payload. Response frames carry
//! one leading tag byte (see the crate docs).

use bytes::{Bytes, BytesMut};
use wtransport::error::{StreamReadExactError, StreamWriteError};
use wtransport::stream::{RecvStream, SendStream};

/// Response frame tag: payload is a prost-encoded message.
pub const TAG_MESSAGE: u8 = 0x00;
/// Response frame tag: payload is UTF-8 "CODE: message".
pub const TAG_ERROR: u8 = 0x01;

/// GRPC-SPEC.md §3.6's proposed inbound bound, applied here.
pub const MAX_FRAME: usize = 32 * 1024 * 1024;

/// Framing failures.
#[derive(Debug)]
pub enum FrameError {
    Write(StreamWriteError),
    Read(StreamReadExactError),
    TooLarge(usize),
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::Write(e) => write!(f, "stream write: {e}"),
            FrameError::Read(e) => write!(f, "stream read: {e}"),
            FrameError::TooLarge(n) => write!(f, "frame of {n} bytes exceeds {MAX_FRAME} bound"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Write one frame.
pub async fn write_frame(send: &mut SendStream, payload: &[u8]) -> Result<(), FrameError> {
    let len = u32::try_from(payload.len()).expect("frame too large");
    send.write_all(&len.to_be_bytes())
        .await
        .map_err(FrameError::Write)?;
    send.write_all(payload).await.map_err(FrameError::Write)?;
    Ok(())
}

/// Read one frame. `Ok(None)` is a clean EOF at a frame boundary.
pub async fn read_frame(recv: &mut RecvStream) -> Result<Option<Bytes>, FrameError> {
    let mut len_buf = [0u8; 4];
    match recv.read_exact(&mut len_buf).await {
        Ok(()) => {}
        Err(StreamReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(e) => return Err(FrameError::Read(e)),
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME {
        return Err(FrameError::TooLarge(len));
    }
    let mut buf = BytesMut::zeroed(len);
    recv.read_exact(&mut buf).await.map_err(FrameError::Read)?;
    Ok(Some(buf.freeze()))
}
