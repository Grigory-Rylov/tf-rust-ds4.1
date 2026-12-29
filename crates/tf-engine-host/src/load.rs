//! Shared checkpoint admission and host images. Mirrors `load.zig`.

use crate::pack::{Pack, PackError};
use crate::projection::{self, Projection, ProjectionError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    Pack(PackError),
    CheckpointIndexMismatch,
}

impl From<PackError> for LoadError {
    fn from(e: PackError) -> Self {
        LoadError::Pack(e)
    }
}

/// Strict production checkpoint admission. Pack itself also supports partial header inspection.
pub fn open(dir: &str) -> Result<Pack, LoadError> {
    let p = Pack::open(dir)?;
    if p.missing != 0 {
        return Err(LoadError::CheckpointIndexMismatch);
    }
    for (key, shard) in &p.owner {
        let Some(info) = p.get(key) else {
            return Err(LoadError::CheckpointIndexMismatch);
        };
        if p.files.get(info.file as usize).map(String::as_str) != Some(shard.as_str()) {
            return Err(LoadError::CheckpointIndexMismatch);
        }
    }
    Ok(p)
}

pub fn projection(pack: &Pack, prefix: &str) -> Result<Projection, ProjectionError> {
    projection::read(pack, prefix)
}
