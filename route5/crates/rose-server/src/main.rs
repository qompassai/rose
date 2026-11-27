//! rose5 — route-5 server binary (skeleton; the adapter and
//! listeners land in step 3 of the build sequence).

fn main() -> anyhow::Result<()> {
    let _backend = rose_core::backend_smoke()?;
    println!("rose5 skeleton: llama backend initialised");
    Ok(())
}
