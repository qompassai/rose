//! EXPERIMENTAL — WebTransport adapter for the route-5 owned core.
//!
//! This crate is a PILOT DOOR, not a production seat. WebTransport
//! is an IETF draft protocol and the Rust `wtransport` stack
//! (pinned `=0.7.2`, see Cargo.toml) describes itself as not
//! completely production-ready. Networks that block UDP cannot
//! reach this door at all; the gRPC door (GRPC-SPEC.md) remains
//! the primary adapter and the fallback for every consumer.
//!
//! The adapter is a translation layer only, mirroring the tonic
//! adapter's shape (GRPC-SPEC.md §3.1): protobuf messages from
//! `rose.core.v1` (the pilot lane's proto tree is the contract of
//! record when it lands; the tree under `proto/` mirrors
//! GRPC-SPEC.md §1 so the rebase is a drop-in) are carried over
//! QUIC streams, one RPC per bidirectional stream:
//!
//!   frame 0: method path, UTF-8 (e.g. "/rose.core.v1.ChatService/Chat")
//!   frame 1: the request message (prost-encoded)
//!   then:    response frames, each 1 tag byte + prost payload
//!            (0x00 = message, 0x01 = error "CODE: message"),
//!            then the send stream is finished.
//!
//! Frames are u32 big-endian length-prefixed. This framing is
//! WebTransport-adapter-local (the tonic adapter's framing is
//! gRPC's own); it carries the same messages and the same core
//! semantics — transport changes delivery, never semantics.
//!
//! Cancellation: a client stream reset (or send-stream drop) is
//! mapped to generation cancellation, exactly as GRPC-SPEC.md
//! §3.3 maps a gRPC RST_STREAM. Datagrams are used ONLY for
//! non-semantic traffic (presence/progress pings); tokens never
//! ride datagrams (TRANSPORT-SURVEY.md, WebTransport entry).

pub mod adapter;
pub mod client;
pub mod core;
pub mod fake;
pub mod framing;

/// Generated protobuf types for `rose.core.v1`.
pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/rose.core.v1.rs"));
}
