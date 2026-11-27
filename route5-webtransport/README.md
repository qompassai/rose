# rose-route5-webtransport — EXPERIMENTAL

WebTransport (HTTP/3 / QUIC) adapter for the route-5 owned core:
the second adapter under the same core as the gRPC/tonic adapter
(GRPC-SPEC.md), carrying the same rose.core.v1 protobuf semantics
over QUIC streams and datagrams.

EXPERIMENTAL — pilot door, not a production seat. WebTransport is
an IETF draft protocol; the Rust wtransport stack (pinned =0.7.2)
describes itself as not completely production-ready. Networks
that block UDP cannot reach this door; consumers fall back to the
gRPC door. No consumer flips are authorised through this adapter.

The reference client enables the wtransport feature
"dangerous-configuration" solely to skip certificate validation
against the loopback pilot's self-signed identity. That is a
test-harness property, never a serving property.

Full record: ~/workspace/rose-route5-study-20261127/WEBTRANSPORT-RECORD.md
