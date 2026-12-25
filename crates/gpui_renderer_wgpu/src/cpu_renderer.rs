use anyhow::Result;
use std::collections::HashMap;
use gpui::{
    AtlasKey, AtlasTextureId, AtlasTile, Bounds, ContentMask, Hsla, MonochromeSprite,
    PlatformAtlas, PolychromeSprite, PrimitiveBatch, Quad, ScaledPixels, Scene, Size, TileId,
    Underline,
};
use parking_lot::Mutex;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::Arc;
use tiny_skia::{Color, FillRule, Mask, Paint, PathBuilder, Pixmap, PixmapPaint, Rect, Stroke, Transform};

/// Returns `true` when Wolide/GPUI should prefer the 2D CPU software rasterizer.
pub fn should_use_cpu_renderer() -> bool {
    std::env::var("WOLIDE_CPU_RENDER").as_deref() == Ok("1")
        || std::env::var("ZED_ALLOW_EMULATED_GPU").as_deref() == Ok("1")
}

struct CpuAtlasEntry {
    tile: AtlasTile,
}

/// CPU-backed texture/glyph atlas for [`CpuRenderer`].
pub struct CpuAtlas {
    entries: Mutex<HashMap<AtlasKey, CpuAtlasEntry>>,
    tiles_by_id: Mutex<HashMap<u32, Vec<u8>>>,
    next_tile_id: Mutex<u32>,
    glyphs_invalidated: Mutex<bool>,
}

impl Default for CpuAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuAtlas {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::default()),
            tiles_by_id: Mutex::new(HashMap::default()),
            next_tile_id: Mutex::new(1),
            glyphs_invalidated: Mutex::new(false),
        }
    }
}

impl PlatformAtlas for CpuAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<gpui::DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        if let Some(existing) = self.entries.lock().get(&key) {
            return Ok(Some(existing.tile.clone()));
        }

        let Some((size, bytes)) = build()? else {
            return Ok(None);
        };

        let mut next_id = self.next_tile_id.lock();
        let id = *next_id;
        *next_id = next_id.wrapping_add(1).max(1);
        drop(next_id);

        let tile_id = TileId(id);
        let kind = key.texture_kind();
        let tile = AtlasTile {
            texture_id: AtlasTextureId { index: 0, kind },
            tile_id,
            padding: 0,
            bounds: Bounds {
                origin: Default::default(),
                size,
            },
        };

        let pixels = bytes.into_owned();
        self.tiles_by_id.lock().insert(tile_id.0, pixels);
        self.entries.lock().insert(
            key,
            CpuAtlasEntry {
                tile: tile.clone(),
            },
        );
        Ok(Some(tile))
    }

    fn remove(&self, key: &AtlasKey) {
        if let Some(entry) = self.entries.lock().remove(key) {
            self.tiles_by_id.lock().remove(&entry.tile.tile_id.0);
            *self.glyphs_invalidated.lock() = true;
        }
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        let mut entries = self.entries.lock();
        let mut tiles = self.tiles_by_id.lock();
        let before = entries.len();
        entries.retain(|key, entry| {
            let keep = !predicate(key);
            if !keep {
                tiles.remove(&entry.tile.tile_id.0);
            }
            keep
        });
        if entries.len() != before {
            *self.glyphs_invalidated.lock() = true;
        }
    }

    fn texture_bytes(&self, _id: AtlasTextureId) -> usize {
        self.tiles_by_id.lock().values().map(|v| v.len()).sum()
    }

    fn take_glyphs_invalidated(&self) -> bool {
        std::mem::take(&mut *self.glyphs_invalidated.lock())
    }
}

/// Lightweight 2D CPU software rasterizer using `tiny-skia` and `softbuffer`.
pub struct CpuRenderer {
    pixmap: Pixmap,
    atlas: Arc<CpuAtlas>,
}

impl CpuRenderer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let pixmap = Pixmap::new(width.max(1), height.max(1))
            .ok_or_else(|| anyhow::anyhow!("failed to allocate CPU framebuffer"))?;
        Ok(Self {
            pixmap,
            atlas: Arc::new(CpuAtlas::new()),
        })
    }

    pub fn atlas(&self) -> Arc<CpuAtlas> {
        Arc::clone(&self.atlas)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        let w = width.max(1);
        let h = height.max(1);
        if self.pixmap.width() != w || self.pixmap.height() != h {
            self.pixmap = Pixmap::new(w, h)
                .ok_or_else(|| anyhow::anyhow!("failed to resize CPU framebuffer"))?;
        }
        Ok(())
    }

    pub fn draw(&mut self, scene: &Scene, clear_color: Hsla) {
        self.pixmap.fill(hsla_to_skia_color(clear_color));

        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Quads(range) => {
                    for quad in &scene.quads[range] {
                        self.draw_quad(quad);
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    for underline in &scene.underlines[range] {
                        self.draw_underline(underline);
                    }
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    for sprite in &scene.monochrome_sprites[range] {
                        self.draw_monochrome_sprite(sprite);
                    }
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    for sprite in &scene.polychrome_sprites[range] {
                        self.draw_polychrome_sprite(sprite);
                    }
                }
                PrimitiveBatch::Shadows(_)
                | PrimitiveBatch::Paths(_)
                | PrimitiveBatch::SubpixelSprites { .. }
                | PrimitiveBatch::Surfaces(_)
                | PrimitiveBatch::NativeViews(_) => {}
            }
        }
    }

    pub fn pixels_rgba(&self) -> &[u8] {
        self.pixmap.data()
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn present_to_surface<D, W>(
        &mut self,
        surface: &mut softbuffer::Surface<D, W>,
        width: u32,
        height: u32,
    ) -> Result<()>
    where
        D: raw_window_handle::HasDisplayHandle,
        W: raw_window_handle::HasWindowHandle,
    {
        let w = NonZeroU32::new(width.max(1)).expect("non-zero width");
        let h = NonZeroU32::new(height.max(1)).expect("non-zero height");
        surface
            .resize(w, h)
            .map_err(|e| anyhow::anyhow!("softbuffer resize failed: {e}"))?;
        let mut buffer = surface
            .buffer_mut()
            .map_err(|e| anyhow::anyhow!("softbuffer buffer_mut failed: {e}"))?;
        let src = self.pixmap.data();
        for (dst_pixel, rgba) in buffer.iter_mut().zip(src.chunks_exact(4)) {
            let r = rgba[0] as u32;
            let g = rgba[1] as u32;
            let b = rgba[2] as u32;
            *dst_pixel = (r << 16) | (g << 8) | b;
        }
        buffer
            .present()
            .map_err(|e| anyhow::anyhow!("softbuffer present failed: {e}"))?;
        Ok(())
    }

    fn build_clip_mask(&self, mask_bounds: ContentMask<ScaledPixels>) -> Option<Mask> {
        let mut mask = Mask::new(self.pixmap.width(), self.pixmap.height())?;
        let rect = bounds_to_rect(mask_bounds.bounds)?;
        let path = PathBuilder::from_rect(rect);
        mask.fill_path(&path, FillRule::Winding, false, Transform::identity());
        Some(mask)
    }

    fn draw_quad(&mut self, quad: &Quad) {
        let Some(rect) = bounds_to_rect(quad.bounds) else {
            return;
        };
        let clip_mask = self.build_clip_mask(quad.content_mask);
        let radius = quad.corner_radii.top_left.0.max(0.0);
        let path = rounded_rect_path(rect, radius);

        if let Some(solid) = quad.background.as_solid() {
            let mut paint = Paint::default();
            paint.set_color(hsla_to_skia_color(solid));
            paint.anti_alias = true;
            self.pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                clip_mask.as_ref(),
            );
        }

        let border_width = quad.border_widths.top.0.max(0.0);
        if border_width > 0.0 && !quad.border_color.is_transparent() {
            let mut paint = Paint::default();
            paint.set_color(hsla_to_skia_color(quad.border_color));
            paint.anti_alias = true;
            let stroke = Stroke {
                width: border_width,
                ..Default::default()
            };
            self.pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                clip_mask.as_ref(),
            );
        }
    }

    fn draw_underline(&mut self, underline: &Underline) {
        let Some(rect) = bounds_to_rect(underline.bounds) else {
            return;
        };
        let clip_mask = self.build_clip_mask(underline.content_mask);
        let mut paint = Paint::default();
        paint.set_color(hsla_to_skia_color(underline.color));
        self.pixmap.fill_rect(
            rect,
            &paint,
            Transform::identity(),
            clip_mask.as_ref(),
        );
    }

    fn draw_monochrome_sprite(&mut self, sprite: &MonochromeSprite) {
        let tiles = self.atlas.tiles_by_id.lock();
        let Some(alpha_bytes) = tiles.get(&sprite.tile.tile_id.0) else {
            return;
        };
        let w = sprite.tile.bounds.size.width.0.max(0) as u32;
        let h = sprite.tile.bounds.size.height.0.max(0) as u32;
        if w == 0 || h == 0 || alpha_bytes.len() < (w * h) as usize {
            return;
        }
        let Some(mut glyph) = Pixmap::new(w, h) else {
            return;
        };
        let rgb = sprite.color.to_rgb();
        let r = (rgb.r * 255.0).clamp(0.0, 255.0) as u8;
        let g = (rgb.g * 255.0).clamp(0.0, 255.0) as u8;
        let b = (rgb.b * 255.0).clamp(0.0, 255.0) as u8;
        let base_a = rgb.a.clamp(0.0, 1.0);
        for (dst, &a_byte) in glyph.data_mut().chunks_exact_mut(4).zip(alpha_bytes.iter()) {
            let a = ((a_byte as f32 / 255.0) * base_a * 255.0).clamp(0.0, 255.0) as u8;
            dst[0] = ((r as u16 * a as u16) / 255) as u8;
            dst[1] = ((g as u16 * a as u16) / 255) as u8;
            dst[2] = ((b as u16 * a as u16) / 255) as u8;
            dst[3] = a;
        }
        let clip_mask = self.build_clip_mask(sprite.content_mask);
        self.pixmap.draw_pixmap(
            sprite.bounds.origin.x.0 as i32,
            sprite.bounds.origin.y.0 as i32,
            glyph.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            clip_mask.as_ref(),
        );
    }

    fn draw_polychrome_sprite(&mut self, sprite: &PolychromeSprite) {
        let tiles = self.atlas.tiles_by_id.lock();
        let Some(rgba_bytes) = tiles.get(&sprite.tile.tile_id.0) else {
            return;
        };
        let w = sprite.tile.bounds.size.width.0.max(0) as u32;
        let h = sprite.tile.bounds.size.height.0.max(0) as u32;
        if w == 0 || h == 0 || rgba_bytes.len() < (w * h * 4) as usize {
            return;
        }
        let Some(mut img) = Pixmap::new(w, h) else {
            return;
        };
        img.data_mut().copy_from_slice(&rgba_bytes[..(w * h * 4) as usize]);
        let clip_mask = self.build_clip_mask(sprite.content_mask);
        self.pixmap.draw_pixmap(
            sprite.bounds.origin.x.0 as i32,
            sprite.bounds.origin.y.0 as i32,
            img.as_ref(),
            &PixmapPaint {
                opacity: sprite.opacity,
                ..Default::default()
            },
            Transform::identity(),
            clip_mask.as_ref(),
        );
    }
}

fn hsla_to_skia_color(hsla: Hsla) -> Color {
    let rgb = hsla.to_rgb();
    Color::from_rgba(
        rgb.r.clamp(0.0, 1.0),
        rgb.g.clamp(0.0, 1.0),
        rgb.b.clamp(0.0, 1.0),
        rgb.a.clamp(0.0, 1.0),
    )
    .unwrap_or(Color::TRANSPARENT)
}

fn bounds_to_rect(bounds: Bounds<ScaledPixels>) -> Option<Rect> {
    let w = bounds.size.width.0;
    let h = bounds.size.height.0;
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    Rect::from_xywh(bounds.origin.x.0, bounds.origin.y.0, w, h)
}

fn rounded_rect_path(rect: Rect, radius: f32) -> tiny_skia::Path {
    if radius <= 0.5 {
        return PathBuilder::from_rect(rect);
    }
    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5);
    let x = rect.x();
    let y = rect.y();
    let w = rect.width();
    let h = rect.height();
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    pb.finish().unwrap_or_else(|| PathBuilder::from_rect(rect))
}
