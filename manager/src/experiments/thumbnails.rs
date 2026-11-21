//! Lazily derive small, immutable thumbnails from saved preview PNGs.

use super::{png_metadata, random_id, sync_dir, write_new, Failure, GenerationProvenance};
use bytes::Bytes;
use std::{
    fs::{self, File},
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
};
use tokio::{io::AsyncReadExt, sync::Semaphore};

const EDGE: usize = 192;
const MAX_PREVIEW_BYTES: usize = 64 * 1024 * 1024;
const MAX_PREVIEW_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_THUMBNAIL_BYTES: usize = 256 * 1024;
const CACHE_NAME: &str = "thumbnail-192-v1.png";
const PROVENANCE_CACHE_NAME: &str = "thumbnail-192-v2.png";

static JOBS: Semaphore = Semaphore::const_new(2);

pub(super) async fn get(
    folder: PathBuf,
    provenance: Option<GenerationProvenance>,
) -> Result<Bytes, Failure> {
    get_image(folder, "preview.png", provenance).await
}

pub(super) async fn get_image(
    folder: PathBuf,
    filename: &'static str,
    provenance: Option<GenerationProvenance>,
) -> Result<Bytes, Failure> {
    let cache = folder.join(if provenance.is_some() {
        PROVENANCE_CACHE_NAME
    } else {
        CACHE_NAME
    });
    match tokio::fs::File::open(&cache).await {
        Ok(file) => {
            let mut bytes = Vec::new();
            file.take(MAX_THUMBNAIL_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
                .await
                .map_err(Failure::storage)?;
            return validate_size(bytes, MAX_THUMBNAIL_BYTES).map(Bytes::from);
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(Failure::storage(err)),
    }

    let permit = JOBS.acquire().await.map_err(Failure::storage)?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        generate(&folder, filename, &cache, provenance.as_ref()).map(Bytes::from)
    })
    .await
    .map_err(Failure::storage)?
}

fn validate_size(bytes: Vec<u8>, limit: usize) -> Result<Vec<u8>, Failure> {
    if bytes.is_empty() || bytes.len() > limit {
        return Err(Failure::storage("invalid PNG artifact size"));
    }
    Ok(bytes)
}

fn read_limited(file: File, limit: usize) -> Result<Vec<u8>, Failure> {
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(Failure::storage)?;
    validate_size(bytes, limit)
}

fn generate(
    folder: &Path,
    filename: &str,
    cache: &Path,
    provenance: Option<&GenerationProvenance>,
) -> Result<Vec<u8>, Failure> {
    // Another request may have filled the cache while this one waited for a job slot.
    match File::open(cache) {
        Ok(file) => return read_limited(file, MAX_THUMBNAIL_BYTES),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(Failure::storage(err)),
    }

    let input = File::open(folder.join(filename)).map_err(Failure::storage)?;
    let png = read_limited(input, MAX_PREVIEW_BYTES)?;
    let mut thumbnail = resize(&png)?;
    if let Some(provenance) = provenance {
        png_metadata::insert(&mut thumbnail, provenance);
    }
    let thumbnail = validate_size(thumbnail, MAX_THUMBNAIL_BYTES)?;
    let temp = folder.join(format!(".thumbnail-{}", random_id()?));
    let result = write_new(&temp, &thumbnail).and_then(|_| fs::hard_link(&temp, cache));
    let _ = fs::remove_file(temp);
    match result {
        Ok(()) => {
            sync_dir(folder).map_err(Failure::storage)?;
            Ok(thumbnail)
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => read_limited(
            File::open(cache).map_err(Failure::storage)?,
            MAX_THUMBNAIL_BYTES,
        ),
        Err(err) => Err(Failure::storage(err)),
    }
}

fn resize(input: &[u8]) -> Result<Vec<u8>, Failure> {
    let mut decoder = png::Decoder::new_with_limits(
        Cursor::new(input),
        png::Limits {
            bytes: MAX_PREVIEW_BYTES,
        },
    );
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let header = decoder.read_header_info().map_err(Failure::storage)?;
    if u64::from(header.width) * u64::from(header.height) > MAX_PREVIEW_PIXELS {
        return Err(Failure::storage(
            "preview exceeds the thumbnail pixel limit",
        ));
    }
    let mut reader = decoder.read_info().map_err(Failure::storage)?;
    if reader.info().animation_control.is_some() {
        return Err(Failure::storage("experiment previews must be static PNGs"));
    }
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| Failure::storage("invalid preview image dimensions"))?;
    let mut data = vec![0; size];
    let frame = reader.next_frame(&mut data).map_err(Failure::storage)?;
    data.truncate(frame.buffer_size());

    let source = (frame.width as usize, frame.height as usize);
    let longest = source.0.max(source.1);
    let (width, height) = if longest > EDGE {
        let scale = |dimension: usize| ((dimension * EDGE + longest / 2) / longest).max(1);
        (scale(source.0), scale(source.1))
    } else {
        source
    };
    let pixels = if (width, height) == source {
        data
    } else {
        box_average(&data, frame.color_type, source, (width, height))
    };

    let mut output = Vec::new();
    let mut encoder = png::Encoder::new(&mut output, width as u32, height as u32);
    encoder.set_color(frame.color_type);
    encoder
        .write_header()
        .and_then(|mut writer| {
            writer.write_image_data(&pixels)?;
            writer.finish()
        })
        .map_err(Failure::storage)?;
    Ok(output)
}

fn box_average(
    data: &[u8],
    color: png::ColorType,
    (source_width, source_height): (usize, usize),
    (width, height): (usize, usize),
) -> Vec<u8> {
    let channels = color.samples();
    let alpha = matches!(color, png::ColorType::Rgba | png::ColorType::GrayscaleAlpha);
    let colors = if alpha { channels - 1 } else { channels };
    let mut output = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        let top = y * source_height / height;
        let bottom = (y + 1) * source_height / height;
        for x in 0..width {
            let left = x * source_width / width;
            let right = (x + 1) * source_width / width;
            let area = ((right - left) * (bottom - top)) as u64;
            let mut sums = [0u64; 4];
            let mut weight = 0;
            for row in top..bottom {
                let start = (row * source_width + left) * channels;
                let end = (row * source_width + right) * channels;
                for pixel in data[start..end].chunks_exact(channels) {
                    let opacity = if alpha { u64::from(pixel[colors]) } else { 1 };
                    for channel in 0..colors {
                        sums[channel] += u64::from(pixel[channel]) * opacity;
                    }
                    weight += opacity;
                }
            }
            for sum in &sums[..colors] {
                output.push((sum / weight.max(1)) as u8);
            }
            if alpha {
                output.push((weight / area) as u8);
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsampling_preserves_aspect_and_averages_pixels() {
        let mut image = Vec::new();
        let mut encoder = png::Encoder::new(&mut image, 384, 96);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[128, 64, 16, 192, 32, 0].repeat(18432))
            .unwrap();
        writer.finish().unwrap();

        let resized = resize(&image).unwrap();
        let mut reader = png::Decoder::new(Cursor::new(resized)).read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        let frame = reader.next_frame(&mut pixels).unwrap();
        assert_eq!((frame.width, frame.height), (192, 48));
        assert!(pixels.chunks_exact(3).all(|pixel| pixel == [160, 48, 8]));
    }

    #[test]
    fn oversize_preview_is_rejected_at_the_header() {
        let mut image = Vec::new();
        let encoder = png::Encoder::new(&mut image, 8192, 8192);
        drop(encoder.write_header().unwrap());
        let err = resize(&image).unwrap_err();
        assert!(err.2.contains("pixel limit"), "{err:?}");
    }
}
