fn main() {
    prost_build::compile_protos(
        &[
            "proto/rose/core/v1/common.proto",
            "proto/rose/core/v1/chat.proto",
            "proto/rose/core/v1/models.proto",
        ],
        &["proto/"],
    )
    .expect("proto compilation failed");
}
