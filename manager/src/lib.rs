//! radiance manager (docs/MANAGER.md): the library behind the `radiance-manager` binary, split so
//! the integration tests and the fake worker share it.
pub mod arbiter;
pub mod config;
mod experiments;
mod experiment_assets;
pub mod kvsave;
mod litellm;
pub mod protocol;
pub mod routing;
pub mod routes_file;
pub mod logs;
pub mod manager;
pub mod metrics;
pub mod policy;
pub mod pool;
pub mod resolve;
pub mod server;
pub mod vram;

pub mod mcp;
