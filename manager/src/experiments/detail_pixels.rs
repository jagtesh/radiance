//! Detail layer coordinates are decoded output pixels. Patch PNGs carry straight alpha.
use super::Failure;
use png::{BitDepth, ColorType, Decoder, Encoder};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

const MAX_PIXELS: u64 = 4096 * 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    fn contains(self, other: Self) -> bool {
        other.width > 0
            && other.height > 0
            && other.x >= self.x
            && other.y >= self.y
            && u64::from(other.x) + u64::from(other.width)
                <= u64::from(self.x) + u64::from(self.width)
            && u64::from(other.y) + u64::from(other.height)
                <= u64::from(self.y) + u64::from(self.height)
    }

    fn canvas((width, height): (u32, u32)) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

fn reader(bytes: &[u8]) -> Result<png::Reader<Cursor<&[u8]>>, String> {
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        png::Limits {
            bytes: 96 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let info = decoder.read_header_info().map_err(|err| err.to_string())?;
    if u64::from(info.width) * u64::from(info.height) > MAX_PIXELS {
        return Err("detail image exceeds the canvas pixel limit".into());
    }
    let reader = decoder.read_info().map_err(|err| err.to_string())?;
    if reader.info().animation_control.is_some() {
        return Err("expected a single PNG frame".into());
    }
    Ok(reader)
}

pub(super) fn dimensions(bytes: &[u8]) -> Result<(u32, u32), Failure> {
    let reader = reader(bytes).map_err(Failure::storage)?;
    Ok((reader.info().width, reader.info().height))
}

struct Frame {
    size: (u32, u32),
    color: ColorType,
    data: Vec<u8>,
}

impl Frame {
    fn decode(bytes: &[u8], expected: Option<(u32, u32)>) -> Result<Self, String> {
        let mut reader = reader(bytes)?;
        let size = (reader.info().width, reader.info().height);
        if expected.is_some_and(|wanted| size != wanted) {
            return Err("PNG dimensions do not match the pixel rectangle".into());
        }
        let count = reader
            .output_buffer_size()
            .ok_or("invalid detail image buffer size")?;
        let mut data = vec![0; count];
        let frame = reader
            .next_frame(&mut data)
            .map_err(|err| err.to_string())?;
        if frame.bit_depth != BitDepth::Eight || frame.color_type == ColorType::Indexed {
            return Err("expected an 8-bit detail image".into());
        }
        data.truncate(frame.buffer_size());
        Ok(Self {
            size,
            color: frame.color_type,
            data,
        })
    }

    fn rgba(&self, offset: usize) -> [u8; 4] {
        let at = offset * self.color.samples();
        let d = &self.data[at..];
        match self.color {
            ColorType::Grayscale => [d[0], d[0], d[0], 255],
            ColorType::GrayscaleAlpha => [d[0], d[0], d[0], d[1]],
            ColorType::Rgb => [d[0], d[1], d[2], 255],
            ColorType::Rgba => [d[0], d[1], d[2], d[3]],
            ColorType::Indexed => unreachable!("palette expanded during decode"),
        }
    }
}

pub(super) fn alpha_mask(
    canvas: (u32, u32),
    selection: Rect,
    mask_png: Option<&[u8]>,
) -> Result<Vec<u8>, Failure> {
    if !Rect::canvas(canvas).contains(selection)
        || u64::from(selection.width) * u64::from(selection.height) > MAX_PIXELS
    {
        return Err(Failure::invalid(
            "selection must be within the original image",
        ));
    }
    let count = selection.width as usize * selection.height as usize;
    let Some(png) = mask_png else {
        return Ok(vec![255; count]);
    };
    let mask =
        Frame::decode(png, Some((selection.width, selection.height))).map_err(Failure::invalid)?;
    let mut alpha = Vec::with_capacity(count);
    for i in 0..count {
        let [r, g, b, a] = mask.rgba(i);
        if r != g || r != b {
            return Err(Failure::invalid("the detail mask must be grayscale"));
        }
        alpha.push(((u16::from(r) * u16::from(a) + 127) / 255) as u8);
    }
    if alpha.iter().all(|v| *v == 0) {
        return Err(Failure::invalid("paint or select an area to refine"));
    }
    Ok(alpha)
}

pub(super) fn masked_patch(
    tile_png: &[u8],
    tile: Rect,
    selection: Rect,
    alpha: &[u8],
) -> Result<Vec<u8>, Failure> {
    if !tile.contains(selection)
        || u64::from(selection.width) * u64::from(selection.height) != alpha.len() as u64
    {
        return Err(Failure::worker(
            "detail tile does not cover the selected mask",
        ));
    }
    let frame =
        Frame::decode(tile_png, Some((tile.width, tile.height))).map_err(Failure::worker)?;
    let mut output = Vec::with_capacity(alpha.len() * 4);
    for y in 0..selection.height {
        let start = ((selection.y - tile.y + y) as usize) * tile.width as usize
            + (selection.x - tile.x) as usize;
        for x in 0..selection.width {
            let mut rgba = frame.rgba(start + x as usize);
            let coverage = alpha[(y * selection.width + x) as usize];
            rgba[3] = ((u16::from(rgba[3]) * u16::from(coverage) + 127) / 255) as u8;
            output.extend_from_slice(&rgba);
        }
    }
    encode((selection.width, selection.height), &output)
}

fn encode((w, h): (u32, u32), rgba: &[u8]) -> Result<Vec<u8>, Failure> {
    let mut output = Vec::new();
    let mut encoder = Encoder::new(&mut output, w, h);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().map_err(Failure::storage)?;
    writer.write_image_data(rgba).map_err(Failure::storage)?;
    writer.finish().map_err(Failure::storage)?;
    Ok(output)
}

pub(super) struct Composite {
    size: (u32, u32),
    pixels: Vec<u8>,
}

impl Composite {
    pub(super) fn from_png(png: &[u8]) -> Result<Self, Failure> {
        let frame = Frame::decode(png, None).map_err(Failure::storage)?;
        let size = frame.size;
        let pixels = if frame.color == ColorType::Rgba {
            frame.data
        } else {
            (0..size.0 as usize * size.1 as usize)
                .flat_map(|i| frame.rgba(i))
                .collect()
        };
        Ok(Self { size, pixels })
    }

    pub(super) fn place(&mut self, rect: Rect, patch_png: &[u8]) -> Result<(), Failure> {
        if !Rect::canvas(self.size).contains(rect) {
            return Err(Failure::storage("detail layer is outside the canvas"));
        }
        let patch =
            Frame::decode(patch_png, Some((rect.width, rect.height))).map_err(Failure::storage)?;
        for y in 0..rect.height {
            let row = ((rect.y + y) as usize * self.size.0 as usize + rect.x as usize) * 4;
            for x in 0..rect.width {
                let src = patch.rgba((y * rect.width + x) as usize);
                if src[3] == 0 {
                    continue;
                }
                let i = row + x as usize * 4;
                let dst = &mut self.pixels[i..i + 4];
                if src[3] == 255 {
                    dst.copy_from_slice(&src);
                    continue;
                }
                let source = u32::from(src[3]) * 255;
                let lower = u32::from(dst[3]) * (255 - u32::from(src[3]));
                let sum = source + lower;
                for channel in 0..3 {
                    dst[channel] = ((u32::from(src[channel]) * source
                        + u32::from(dst[channel]) * lower
                        + sum / 2)
                        / sum) as u8;
                }
                dst[3] = ((sum + 127) / 255) as u8;
            }
        }
        Ok(())
    }

    pub(super) fn png(&self) -> Result<Vec<u8>, Failure> {
        encode(self.size, &self.pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feather_holes_preservation_overlap_and_order() {
        let rect = Rect {
            x: 1,
            y: 0,
            width: 3,
            height: 1,
        };
        let tile = Rect::canvas((4, 1));
        let source = encode(
            (4, 1),
            &[8, 7, 6, 0, 9, 8, 7, 0, 0, 0, 255, 255, 0, 255, 0, 255],
        )
        .unwrap();
        let red = encode((4, 1), &[255, 0, 0, 255].repeat(4)).unwrap();
        let mask = encode(
            (3, 1),
            &[0, 0, 0, 255, 255, 255, 255, 128, 255, 255, 255, 255],
        )
        .unwrap();
        let alpha = alpha_mask((4, 1), rect, Some(&mask)).unwrap();
        let patch = masked_patch(&red, tile, rect, &alpha).unwrap();
        let mut composed = Composite::from_png(&source).unwrap();
        composed.place(rect, &patch).unwrap();
        assert_eq!(
            composed.pixels,
            [8, 7, 6, 0, 9, 8, 7, 0, 128, 0, 127, 255, 255, 0, 0, 255]
        );
        let green = encode((1, 1), &[0, 255, 0, 255]).unwrap();
        composed
            .place(
                Rect {
                    x: 3,
                    y: 0,
                    width: 1,
                    height: 1,
                },
                &green,
            )
            .unwrap();
        assert_eq!(
            Frame::decode(&composed.png().unwrap(), None)
                .unwrap()
                .rgba(3),
            [0, 255, 0, 255]
        );
        assert!(alpha_mask(
            (4, 1),
            Rect {
                x: u32::MAX,
                ..rect
            },
            None
        )
        .is_err());
        assert!(masked_patch(&green, tile, rect, &alpha).is_err());
    }
}
