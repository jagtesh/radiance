//! Embed generation provenance without decoding or re-encoding the preview.

use super::Failure;
use png::text_metadata::{EncodableTextChunk, TEXtChunk};

// A validated PNG starts with an eight-byte signature and a 25-byte IHDR chunk.
const AFTER_IHDR: usize = 8 + 12 + 13;

pub(super) fn insert(
    png: &mut Vec<u8>,
    generated_at: &str,
    manager_sha256: &str,
    engine_sha256: &str,
) -> Result<(), Failure> {
    let mut metadata = Vec::new();
    for (key, value) in [
        ("radiance.generated_at", generated_at),
        ("radiance.manager_sha256", manager_sha256),
        ("radiance.engine_sha256", engine_sha256),
    ] {
        TEXtChunk::new(key, value)
            .encode(&mut metadata)
            .map_err(Failure::storage)?;
    }

    // Insert before IDAT so metadata is available as soon as readers parse the header.
    png.splice(AFTER_IHDR..AFTER_IHDR, metadata);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn inserts_valid_metadata_and_preserves_every_original_png_byte() {
        let mut original = Vec::new();
        let mut writer = png::Encoder::new(&mut original, 3, 1)
            .write_header()
            .unwrap();
        writer.write_image_data(&[11, 50, 201]).unwrap();
        writer.finish().unwrap();

        let mut tagged = original.clone();
        let timestamp = "2026-11-20T12:02:03Z";
        let manager = "a".repeat(64);
        let engine = "b".repeat(64);
        insert(&mut tagged, timestamp, &manager, &engine).unwrap();

        let extra = tagged.len() - original.len();
        assert_eq!(tagged[..AFTER_IHDR], original[..AFTER_IHDR]);
        assert_eq!(tagged[AFTER_IHDR + extra..], original[AFTER_IHDR..]);
        let mut reader = png::Decoder::new(Cursor::new(tagged)).read_info().unwrap();
        assert_eq!(
            reader.info().uncompressed_latin1_text,
            [
                TEXtChunk::new("radiance.generated_at", timestamp),
                TEXtChunk::new("radiance.manager_sha256", manager),
                TEXtChunk::new("radiance.engine_sha256", engine),
            ]
        );
        let mut pixels = [0; 3];
        reader.next_frame(&mut pixels).unwrap();
        assert_eq!(pixels, [11, 50, 201]);
    }
}
