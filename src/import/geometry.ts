// Pixel-level geometry normalization for imported layers (every buffer comes from the import's PixelBudget):
// - Tight alpha bounding-box cropping (cuts VRAM/vertices 5x-20x on full-canvas part PNGs)
// - Sub-crop extraction (`cropRegion` / pixel crop) & 2D affine baking (`model.js` descriptors / transform manifests)
// - Bilinear straight-alpha resampling & multi-layer compositing (mouth visemes, merged brows)
// - Horizontal splitting of combined dual-eye / dual-lid layers
import { LivLivError } from '../errors'
import { LIMITS } from '../runtime/format'
import type { PixelBudget } from './budget'
import type { AffinePlacement, DecodedImage, RectPx, RigIR, RigIRLayer, SourceCrop } from './types'

export interface AlphaMetrics {
  bbox: RectPx | null
  cx: number
  cy: number
  opaquePixels: number
}

/** Measure tight non-transparent bounding box and alpha-weighted centroid of an RGBA image. */
export function measureAlpha(img: DecodedImage, pad = 2, alphaMin = 8): AlphaMetrics {
  const { width: w, height: h, data } = img
  let x0 = w, y0 = h, x1 = -1, y1 = -1
  let sumW = 0, sumX = 0, sumY = 0, count = 0
  for (let y = 0; y < h; y++) {
    let rowOff = y * w * 4 + 3
    for (let x = 0; x < w; x++, rowOff += 4) {
      const a = data[rowOff]
      if (a >= alphaMin) {
        if (x < x0) x0 = x
        if (x > x1) x1 = x
        if (y < y0) y0 = y
        if (y > y1) y1 = y
        sumW += a
        sumX += x * a
        sumY += y * a
        count++
      }
    }
  }
  if (x1 < x0 || y1 < y0) return { bbox: null, cx: w / 2, cy: h / 2, opaquePixels: 0 }
  const px0 = Math.max(0, x0 - pad)
  const py0 = Math.max(0, y0 - pad)
  const px1 = Math.min(w, x1 + 1 + pad)
  const py1 = Math.min(h, y1 + 1 + pad)
  return {
    bbox: { x: px0, y: py0, w: px1 - px0, h: py1 - py0 },
    cx: sumW > 0 ? sumX / sumW : (x0 + x1) / 2,
    cy: sumW > 0 ? sumY / sumW : (y0 + y1) / 2,
    opaquePixels: count,
  }
}

/** Crop a sub-rectangle from `img` (filling out-of-bounds pixels with transparent zero). */
export function cropImage(img: DecodedImage, rect: RectPx, px: PixelBudget): DecodedImage {
  const rx = Math.round(rect.x), ry = Math.round(rect.y)
  const rw = Math.max(1, Math.round(rect.w)), rh = Math.max(1, Math.round(rect.h))
  const out = px.rgba('make', rw, rh)
  const sx0 = Math.max(0, rx), sy0 = Math.max(0, ry)
  const sx1 = Math.min(img.width, rx + rw), sy1 = Math.min(img.height, ry + rh)
  if (sx1 <= sx0 || sy1 <= sy0) return { width: rw, height: rh, data: out }
  const copyW = sx1 - sx0
  for (let y = sy0; y < sy1; y++) {
    const srcOff = (y * img.width + sx0) * 4
    const dstOff = ((y - ry) * rw + (sx0 - rx)) * 4
    out.set(img.data.subarray(srcOff, srcOff + copyW * 4), dstOff)
  }
  return { width: rw, height: rh, data: out }
}

/** Premultiplied-alpha bilinear resize into `dstW x dstH` (avoids dark fringes on semi-transparent edges). */
export function resizeImage(img: DecodedImage, dstW: number, dstH: number, px: PixelBudget): DecodedImage {
  const w = Math.max(1, Math.round(dstW)), h = Math.max(1, Math.round(dstH))
  if (img.width === w && img.height === h) return img
  const out = px.rgba('make', w, h)
  const sw = img.width, sh = img.height, src = img.data
  const sxScale = sw / w, syScale = sh / h
  for (let dy = 0; dy < h; dy++) {
    const fy = (dy + 0.5) * syScale - 0.5
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)))
    const y1 = Math.min(sh - 1, y0 + 1)
    const wy = Math.max(0, Math.min(1, fy - y0))
    for (let dx = 0; dx < w; dx++) {
      const fx = (dx + 0.5) * sxScale - 0.5
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)))
      const x1 = Math.min(sw - 1, x0 + 1)
      const wx = Math.max(0, Math.min(1, fx - x0))
      const i00 = (y0 * sw + x0) * 4, i10 = (y0 * sw + x1) * 4
      const i01 = (y1 * sw + x0) * 4, i11 = (y1 * sw + x1) * 4
      const w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy
      const a00 = src[i00 + 3], a10 = src[i10 + 3], a01 = src[i01 + 3], a11 = src[i11 + 3]
      const a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11
      const o = (dy * w + dx) * 4
      if (a > 0.5) {
        const inv = 1 / a
        out[o] = Math.round((src[i00] * a00 * w00 + src[i10] * a10 * w10 + src[i01] * a01 * w01 + src[i11] * a11 * w11) * inv)
        out[o + 1] = Math.round((src[i00 + 1] * a00 * w00 + src[i10 + 1] * a10 * w10 + src[i01 + 1] * a01 * w01 + src[i11 + 1] * a11 * w11) * inv)
        out[o + 2] = Math.round((src[i00 + 2] * a00 * w00 + src[i10 + 2] * a10 * w10 + src[i01 + 2] * a01 * w01 + src[i11 + 2] * a11 * w11) * inv)
        out[o + 3] = Math.round(a)
      }
    }
  }
  return { width: w, height: h, data: out }
}

/** Bake an affine placement (`canvas = pos + rot(r) * s * (src - anchor)`) onto canvas coordinates and tight-crop. */
export function bakeAffinePlacement(img: DecodedImage, af: AffinePlacement, canvasW: number, canvasH: number, px: PixelBudget): { image: DecodedImage; rect: RectPx } | null {
  const cos = Math.cos(af.rotation), sin = Math.sin(af.rotation), sc = af.scale
  if (!(sc > 1e-4)) return null
  // Project 4 corners of img to find target canvas bounding box
  const corners = [[0, 0], [img.width, 0], [img.width, img.height], [0, img.height]]
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
  for (const [cx, cy] of corners) {
    const dx = (cx - af.anchor.x) * sc, dy = (cy - af.anchor.y) * sc
    const px = af.position.x + dx * cos - dy * sin
    const py = af.position.y + dx * sin + dy * cos
    if (px < x0) x0 = px; if (px > x1) x1 = px
    if (py < y0) y0 = py; if (py > y1) y1 = py
  }
  const ix0 = Math.max(0, Math.floor(x0)), iy0 = Math.max(0, Math.floor(y0))
  const ix1 = Math.min(canvasW, Math.ceil(x1)), iy1 = Math.min(canvasH, Math.ceil(y1))
  const rw = ix1 - ix0, rh = iy1 - iy0
  if (rw <= 0 || rh <= 0) return null

  // the whole placed box is worked through (and charged) even when it comes out empty
  const out = px.rgba('make', rw, rh)
  const invS = 1 / sc, sw = img.width, sh = img.height, src = img.data
  for (let dy = 0; dy < rh; dy++) {
    const py = iy0 + dy + 0.5 - af.position.y
    for (let dx = 0; dx < rw; dx++) {
      const px = ix0 + dx + 0.5 - af.position.x
      // Inverse transform: src = anchor + rot(-r) * (canvas - pos) / scale
      const sx = af.anchor.x + (px * cos + py * sin) * invS - 0.5
      const sy = af.anchor.y + (-px * sin + py * cos) * invS - 0.5
      if (sx < -0.5 || sy < -0.5 || sx >= sw - 0.5 || sy >= sh - 0.5) continue
      const xA = Math.max(0, Math.min(sw - 1, Math.floor(sx)))
      const yA = Math.max(0, Math.min(sh - 1, Math.floor(sy)))
      const xB = Math.min(sw - 1, xA + 1), yB = Math.min(sh - 1, yA + 1)
      const wx = Math.max(0, Math.min(1, sx - xA)), wy = Math.max(0, Math.min(1, sy - yA))
      const i00 = (yA * sw + xA) * 4, i10 = (yA * sw + xB) * 4
      const i01 = (yB * sw + xA) * 4, i11 = (yB * sw + xB) * 4
      const w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy
      const a00 = src[i00 + 3], a10 = src[i10 + 3], a01 = src[i01 + 3], a11 = src[i11 + 3]
      const a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11
      if (a > 0.5) {
        const inv = 1 / a, o = (dy * rw + dx) * 4
        out[o] = Math.round((src[i00] * a00 * w00 + src[i10] * a10 * w10 + src[i01] * a01 * w01 + src[i11] * a11 * w11) * inv)
        out[o + 1] = Math.round((src[i00 + 1] * a00 * w00 + src[i10 + 1] * a10 * w10 + src[i01 + 1] * a01 * w01 + src[i11 + 1] * a11 * w11) * inv)
        out[o + 2] = Math.round((src[i00 + 2] * a00 * w00 + src[i10 + 2] * a10 * w10 + src[i01 + 2] * a01 * w01 + src[i11 + 2] * a11 * w11) * inv)
        out[o + 3] = Math.round(a)
      }
    }
  }
  const baked: DecodedImage = { width: rw, height: rh, data: out }
  const m = measureAlpha(baked, 2)
  if (!m.bbox) return null
  return {
    image: cropImage(baked, m.bbox, px),
    rect: { x: ix0 + m.bbox.x, y: iy0 + m.bbox.y, w: m.bbox.w, h: m.bbox.h },
  }
}

/** Alpha-composite multiple positioned RGBA images (back-to-front) onto a single target canvas rectangle. */
export function compositeIntoRect(items: { image: DecodedImage; rect: RectPx; opacity?: number }[], target: RectPx, px: PixelBudget): DecodedImage {
  const tw = Math.max(1, Math.round(target.w)), th = Math.max(1, Math.round(target.h))
  const tx = Math.round(target.x), ty = Math.round(target.y)
  const dst = px.rgba('make', tw, th)

  for (const item of items) {
    const img = item.image, rx = Math.round(item.rect.x), ry = Math.round(item.rect.y)
    const op = item.opacity ?? 1
    if (op <= 0) continue
    const x0 = Math.max(tx, rx), y0 = Math.max(ty, ry)
    const x1 = Math.min(tx + tw, rx + img.width), y1 = Math.min(ty + th, ry + img.height)
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const si = ((y - ry) * img.width + (x - rx)) * 4
        const sa = (img.data[si + 3] / 255) * op
        if (sa <= 0) continue
        const di = ((y - ty) * tw + (x - tx)) * 4
        const da = dst[di + 3] / 255
        const oa = sa + da * (1 - sa)
        if (oa > 1e-5) {
          const inv = 1 / oa
          dst[di] = Math.round((img.data[si] * sa + dst[di] * da * (1 - sa)) * inv)
          dst[di + 1] = Math.round((img.data[si + 1] * sa + dst[di + 1] * da * (1 - sa)) * inv)
          dst[di + 2] = Math.round((img.data[si + 2] * sa + dst[di + 2] * da * (1 - sa)) * inv)
          dst[di + 3] = Math.round(oa * 255)
        }
      }
    }
  }
  return { width: tw, height: th, data: dst }
}

/** Split an image horizontally at canvas coordinate `splitX` into left and right tight-cropped halves. */
export function splitImageAtX(img: DecodedImage, rect: RectPx, splitX: number, px: PixelBudget): {
  left: { image: DecodedImage; rect: RectPx } | null
  right: { image: DecodedImage; rect: RectPx } | null
} {
  const localX = Math.max(0, Math.min(img.width, Math.round(splitX - rect.x)))
  const makeHalf = (x0: number, x1: number) => {
    if (x1 <= x0) return null
    const sub = cropImage(img, { x: x0, y: 0, w: x1 - x0, h: img.height }, px)
    const m = measureAlpha(sub, 2)
    if (!m.bbox) return null
    return {
      image: cropImage(sub, m.bbox, px),
      rect: { x: rect.x + x0 + m.bbox.x, y: rect.y + m.bbox.y, w: m.bbox.w, h: m.bbox.h },
    }
  }
  return {
    left: makeHalf(0, localX),
    right: makeHalf(localX, img.width),
  }
}

export interface NormalizedLayer {
  layer: RigIRLayer
  image: DecodedImage
  rect: RectPx
  cx: number
  cy: number
  opaquePixels: number
}

function applySourceCrop(img: DecodedImage, crop: SourceCrop, px: PixelBudget): { image: DecodedImage; offsetX: number; offsetY: number } {
  const x0 = crop.unit === 'norm' ? Math.floor(crop.x0 * img.width) : Math.floor(crop.x0)
  const y0 = crop.unit === 'norm' ? Math.floor(crop.y0 * img.height) : Math.floor(crop.y0)
  const x1 = crop.unit === 'norm' ? Math.ceil(crop.x1 * img.width) : Math.ceil(crop.x1)
  const y1 = crop.unit === 'norm' ? Math.ceil(crop.y1 * img.height) : Math.ceil(crop.y1)
  const cw = Math.max(1, x1 - x0), ch = Math.max(1, y1 - y0)
  return { image: cropImage(img, { x: x0, y: y0, w: cw, h: ch }, px), offsetX: x0, offsetY: y0 }
}

/** Decode, crop, align, and measure every layer of a RigIR into canvas-clamped tight RGBA buffers. Pixels are spent
 *  from `px` (readModel only sees the result); the canvas is held to LIMITS.canvas. */
export async function normalizeLayers(
  ir: RigIR,
  px: PixelBudget,
  signal?: AbortSignal,
): Promise<{ canvas: [number, number]; layers: NormalizedLayer[]; fixes: string[] }> {
  const fixes: string[] = []
  let [cw, ch] = ir.canvas
  let croppedFullCanvas = 0
  const checkCanvas = () => {
    if (cw > LIMITS.canvas || ch > LIMITS.canvas) throw new LivLivError('too-large', `LivLiv import: the canvas is ${cw} × ${ch}, larger than ${LIMITS.canvas}`)
  }
  checkCanvas()

  // Sort strictly by zIndex (preserving original index on ties)
  const ordered = ir.layers
    .map((l, idx) => ({ l, idx }))
    .sort((a, b) => (a.l.zIndex !== b.l.zIndex ? a.l.zIndex - b.l.zIndex : a.idx - b.idx))

  const decodedAll: { layer: RigIRLayer; img: DecodedImage }[] = []
  for (const { l } of ordered) {
    signal?.throwIfAborted()
    let img: DecodedImage
    if (l.rgba) {
      img = l.rgba
    } else if (l.blob) {
      img = await px.decode(l.blob, l.sourcePath ?? l.name)
    } else {
      continue
    }
    if (cw <= 0 || ch <= 0) {
      cw = img.width
      ch = img.height
      checkCanvas()
    }
    decodedAll.push({ layer: l, img })
  }

  if (cw <= 0 || ch <= 0) { cw = 1024; ch = 1024 }

  const out: NormalizedLayer[] = []
  for (const { layer, img: rawImg } of decodedAll) {
    signal?.throwIfAborted()
    let img = rawImg
    let cropOffX = 0, cropOffY = 0
    if (layer.crop) {
      const c = applySourceCrop(img, layer.crop, px)
      img = c.image
      cropOffX = c.offsetX
      cropOffY = c.offsetY
    }

    let finalImg: DecodedImage
    let finalRect: RectPx

    if (layer.affine) {
      const baked = bakeAffinePlacement(img, layer.affine, cw, ch, px)
      if (!baked) continue
      finalImg = baked.image
      finalRect = baked.rect
    } else {
      // Determine whether this image is full-canvas (at canvas size or same aspect ratio) or pre-cropped
      const isExactCanvas = Math.abs(img.width - cw) <= 4 && Math.abs(img.height - ch) <= 4
      const aspectRatio = img.width / Math.max(1, img.height)
      const canvasRatio = cw / Math.max(1, ch)
      const isScaledCanvas = !layer.crop && Math.abs(aspectRatio - canvasRatio) < 0.03 && (!layer.rect || (layer.rect.w > 0 && Math.abs(img.width - layer.rect.w) > Math.max(8, layer.rect.w * 0.15)))

      if (layer.crop) {
        // Cropped from a full-canvas (or scaled full-canvas) sheet
        const sx = cw / Math.max(1, rawImg.width), sy = ch / Math.max(1, rawImg.height)
        const scaled = (Math.abs(sx - 1) > 0.01 || Math.abs(sy - 1) > 0.01)
          ? resizeImage(img, Math.round(img.width * sx), Math.round(img.height * sy), px)
          : img
        const m = measureAlpha(scaled, 2)
        if (!m.bbox) continue
        finalImg = cropImage(scaled, m.bbox, px)
        finalRect = {
          x: Math.round(cropOffX * sx) + m.bbox.x,
          y: Math.round(cropOffY * sy) + m.bbox.y,
          w: m.bbox.w,
          h: m.bbox.h,
        }
      } else if (layer.fullCanvas || isExactCanvas || !layer.rect || (isScaledCanvas && layer.rect.w > 0 && img.width > layer.rect.w * 1.15)) {
        const work = (img.width !== cw || img.height !== ch) ? resizeImage(img, cw, ch, px) : img
        const m = measureAlpha(work, 2)
        if (!m.bbox) continue
        finalImg = cropImage(work, m.bbox, px)
        finalRect = m.bbox
        croppedFullCanvas++
      } else if (layer.rect.w <= 0 || layer.rect.h <= 0) {
        // Position-only cropped PNG (e.g., a `parts@1` part at x, y with natural w, h)
        const m = measureAlpha(img, 2)
        if (!m.bbox) continue
        finalImg = cropImage(img, m.bbox, px)
        finalRect = {
          x: Math.round(layer.rect.x) + m.bbox.x,
          y: Math.round(layer.rect.y) + m.bbox.y,
          w: m.bbox.w,
          h: m.bbox.h,
        }
      } else {
        // Manifest gives explicit cropped rect; resample only if texture dims differ meaningfully
        const rw = Math.max(1, Math.round(layer.rect.w))
        const rh = Math.max(1, Math.round(layer.rect.h))
        const work = (Math.abs(img.width - rw) > 3 || Math.abs(img.height - rh) > 3)
          ? resizeImage(img, rw, rh, px)
          : img
        const m = measureAlpha(work, 2)
        if (!m.bbox) continue
        finalImg = cropImage(work, m.bbox, px)
        finalRect = {
          x: Math.round(layer.rect.x) + m.bbox.x,
          y: Math.round(layer.rect.y) + m.bbox.y,
          w: m.bbox.w,
          h: m.bbox.h,
        }
      }
    }

    // Clamp layer box strictly inside [0, 0, cw, ch] (FORMAT.md §8 rule 6)
    const cx0 = Math.max(0, Math.round(finalRect.x))
    const cy0 = Math.max(0, Math.round(finalRect.y))
    const cx1 = Math.min(cw, Math.round(finalRect.x + finalRect.w))
    const cy1 = Math.min(ch, Math.round(finalRect.y + finalRect.h))
    if (cx1 <= cx0 || cy1 <= cy0) continue

    if (cx0 !== finalRect.x || cy0 !== finalRect.y || cx1 - cx0 !== finalImg.width || cy1 - cy0 !== finalImg.height) {
      finalImg = cropImage(finalImg, {
        x: cx0 - Math.round(finalRect.x),
        y: cy0 - Math.round(finalRect.y),
        w: cx1 - cx0,
        h: cy1 - cy0,
      }, px)
      finalRect = { x: cx0, y: cy0, w: cx1 - cx0, h: cy1 - cy0 }
    }

    // Bake non-1 layer opacity into alpha if specified
    if (layer.opacity !== undefined && layer.opacity < 0.995 && layer.opacity > 0) {
      const d = px.rgba('make', finalImg.width, finalImg.height)
      d.set(finalImg.data)
      for (let i = 3; i < d.length; i += 4) d[i] = Math.round(d[i] * layer.opacity)
      finalImg = { width: finalImg.width, height: finalImg.height, data: d }
    }

    const metrics = measureAlpha(finalImg, 0)
    if (metrics.opaquePixels === 0) continue

    out.push({
      layer,
      image: finalImg,
      rect: finalRect,
      cx: finalRect.x + metrics.cx,
      cy: finalRect.y + metrics.cy,
      opaquePixels: metrics.opaquePixels,
    })
  }

  if (croppedFullCanvas > 0) {
    fixes.push(`Tight-cropped ${croppedFullCanvas} full-canvas layers to opaque bounding boxes`)
  }
  return { canvas: [cw, ch], layers: out, fixes }
}
