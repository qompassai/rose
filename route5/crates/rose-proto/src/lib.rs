//! Generated stubs for `rose.core.v1` (GRPC-SPEC §1).
//!
//! The `.proto` tree under `route5/proto/` is the only contract
//! source; everything here is a build artefact of it.

pub mod rose {
    pub mod core {
        pub mod v1 {
            tonic::include_proto!("rose.core.v1");
        }
    }
}

pub use rose::core::v1;

/// The compiled file descriptor set, for gRPC reflection (§3.5).
pub const FILE_DESCRIPTOR_SET: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rose_core_v1_descriptor.bin"));
