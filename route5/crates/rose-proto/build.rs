use std::{env, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto_root = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?)
        .join("../..")
        .join("proto");
    let protos = [
        "rose/core/v1/common.proto",
        "rose/core/v1/chat.proto",
        "rose/core/v1/generate.proto",
        "rose/core/v1/decision.proto",
        "rose/core/v1/embeddings.proto",
        "rose/core/v1/models.proto",
        "rose/core/v1/residency.proto",
    ];
    let descriptor = PathBuf::from(env::var("OUT_DIR")?).join("rose_core_v1_descriptor.bin");
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .file_descriptor_set_path(&descriptor)
        .compile_protos(&protos, &[proto_root.to_str().unwrap()])?;
    for p in &protos {
        println!("cargo:rerun-if-changed={}", proto_root.join(p).display());
    }
    Ok(())
}
