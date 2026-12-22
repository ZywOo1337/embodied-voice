"""Preview the KUAVO chess camera and mark image coordinates in a browser."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from threading import Lock

import cv2
import numpy as np


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KUAVO 井字棋 · 棋盘观察</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 1.5rem auto; padding: 0 1rem; max-width: 860px;
    font: 16px/1.55 system-ui,sans-serif; color: #18232d; background: #f5f7f9; }
  h1 { margin: 0; font-size: 1.55rem; }
  p { margin: .6rem 0; }
  canvas { width: 100%; max-width: 800px; height: auto; display: block;
    background: #26333f; cursor: crosshair; touch-action: manipulation; }
  button { margin: 0 .45rem .5rem 0; padding: .4rem .75rem; font: inherit; }
  textarea { display: block; width: 100%; min-height: 8.5rem; padding: .5rem;
    font: 14px/1.5 monospace; }
</style>
<main>
  <h1>KUAVO 井字棋 · 棋盘观察</h1>
  <p>冻结画面后，按左上、右上、右下、左下点棋盘黑色外框的四个角。绿色透视网格应贴着实物的外框和内部格线。</p>
  <button id="freeze" disabled>冻结画面</button>
  <button id="automatic" disabled>自动标点（空棋盘）</button>
  <button id="undo" disabled>撤销上一点</button>
  <button id="clear" disabled>清除标点</button>
  <label><input type="checkbox" id="compare" disabled> 对照原识别区（黄色）</label>
  <canvas id="view" width="640" height="480" aria-label="棋盘相机画面"></canvas>
  <p id="status" role="status">正在读取画面…</p>
  <p id="cursor">像素坐标以画面左上为原点。</p>
  <label for="points">棋盘四角像素坐标</label>
  <textarea id="points" readonly></textarea>
</main>
<script>
const roi = __ROI__;
const calibratedCorners = __CORNERS__;
const imageMode = __IMAGE_MODE__;
const labels = ['左上', '右上', '右下', '左下'];
const view = document.querySelector('#view');
const ctx = view.getContext('2d');
const status = document.querySelector('#status');
const cursor = document.querySelector('#cursor');
const freeze = document.querySelector('#freeze');
const automatic = document.querySelector('#automatic');
const undo = document.querySelector('#undo');
const clear = document.querySelector('#clear');
const compare = document.querySelector('#compare');
const output = document.querySelector('#points');
const points = [];
let frame = null;
let frameBlob = null;
let frozen = false;
let requestPending = false;
let lastFrameAt = 0;

function boardProjection(corners) {
  if (corners.length !== 4) return null;
  const clockwise = corners.every(([x, y], i) => {
    const [bx, by] = corners[(i + 1) % 4];
    const [cx, cy] = corners[(i + 2) % 4];
    return (bx - x) * (cy - by) - (by - y) * (cx - bx) > 0;
  });
  const [[left, top], [right, upper], [farRight, bottom], [farLeft, lower]] = corners;
  if (!clockwise || left >= right || farLeft >= farRight || top >= lower || upper >= bottom) return null;

  // Map the four corners of the unit square onto the clicked quadrilateral.
  const dx1 = right - farRight, dx2 = farLeft - farRight;
  const dy1 = upper - bottom, dy2 = lower - bottom;
  const dx3 = left - right + farRight - farLeft;
  const dy3 = top - upper + bottom - lower;
  const determinant = dx1 * dy2 - dx2 * dy1;
  const g = (dx3 * dy2 - dx2 * dy3) / determinant;
  const h = (dx1 * dy3 - dx3 * dy1) / determinant;
  return (u, v) => {
    const scale = 1 + g * u + h * v;
    return [
      (left + (right * (1 + g) - left) * u + (farLeft * (1 + h) - left) * v) / scale,
      (top + (upper * (1 + g) - top) * u + (lower * (1 + h) - top) * v) / scale,
    ];
  };
}

function drawLegacyGrid(w, h) {
  const [x0, y0, x3, y3] = roi.map((ratio, index) => Math.floor(ratio * (index % 2 ? h : w)));
  ctx.beginPath();
  ctx.rect(x0, y0, x3 - x0, y3 - y0);
  for (const split of [.35, .65]) {
    const x = Math.floor(x0 + split * (x3 - x0));
    const y = Math.floor(y0 + split * (y3 - y0));
    ctx.moveTo(x, y0); ctx.lineTo(x, y3);
    ctx.moveTo(x0, y); ctx.lineTo(x3, y);
  }
  ctx.strokeStyle = '#ffde37';
  ctx.lineWidth = 2;
  ctx.stroke();
}

function draw() {
  const {width: w, height: h} = view;
  const corners = points.length ? points : calibratedCorners;
  const project = boardProjection(corners);
  compare.disabled = !project;
  ctx.drawImage(frame, 0, 0);
  if (!project || compare.checked) drawLegacyGrid(w, h);

  ctx.beginPath();
  corners.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  if (project) {
    ctx.closePath();
    for (const split of [1 / 3, 2 / 3]) {
      ctx.moveTo(...project(split, 0)); ctx.lineTo(...project(split, 1));
      ctx.moveTo(...project(0, split)); ctx.lineTo(...project(1, split));
    }
  }
  ctx.strokeStyle = '#4dffdb';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#4dffdb';
  ctx.font = 'bold 17px system-ui';
  points.forEach(([x, y], i) => {
    ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillText(i + 1, x + 7, y - 6);
  });
}

function showPoints() {
  const {width: w, height: h} = view;
  undo.disabled = clear.disabled = !points.length;
  const project = boardProjection(points);
  const lines = [`图像 ${w} × ${h} 像素`, ...points.map(([x, y], i) => `${labels[i]} (${x}, ${y})`)];
  if (project) {
    lines.push('', JSON.stringify({width: w, height: h, corners: points}));
    status.textContent = '已画出透视九宫格。核对内部格线后，复制下方坐标；这些点用于图像定位。';
  } else if (points.length === 4) {
    status.textContent = '四点顺序或位置有误。请撤销或清除后重标。';
  } else {
    status.textContent = `画面已冻结。请点击${labels[points.length]}角。`;
  }
  output.value = lines.join('\n');
  draw();
}

function pixel(event) {
  const bounds = view.getBoundingClientRect();
  return [
    Math.min(view.width - 1, Math.max(0, Math.floor((event.clientX - bounds.left) * view.width / bounds.width))),
    Math.min(view.height - 1, Math.max(0, Math.floor((event.clientY - bounds.top) * view.height / bounds.height))),
  ];
}
view.addEventListener('pointermove', event => { cursor.textContent = `像素坐标 (${pixel(event).join(', ')})`; });
view.addEventListener('click', event => {
  if (!frozen || points.length === 4) return;
  points.push(pixel(event));
  showPoints();
});
undo.onclick = () => { points.pop(); showPoints(); };
clear.onclick = () => { points.length = 0; showPoints(); };
compare.onchange = () => draw();
freeze.onclick = () => {
  frozen = !frozen;
  automatic.disabled = !frozen;
  freeze.textContent = frozen ? '恢复画面' : '冻结画面';
  points.length = 0;
  if (frozen) {
    showPoints();
  } else {
    output.value = '';
    undo.disabled = clear.disabled = true;
    compare.checked = false;
    compare.disabled = true;
    if (imageMode) {
      draw();
      status.textContent = `保存的照片 · ${view.width} × ${view.height}`;
    } else {
      freeze.disabled = true;
      status.textContent = '正在读取新画面…';
      refresh();
    }
  }
};

automatic.onclick = async () => {
  freeze.disabled = automatic.disabled = true;
  status.textContent = '正在找棋盘外框和内部格线…';
  try {
    const response = await fetch('/corners', {
      method: 'POST', body: frameBlob, signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error('服务暂时无法处理画面。');
    const {corners} = await response.json();
    if (!boardProjection(corners)) {
      status.textContent = '没有找到完整的空棋盘。请确认棋盘完整入镜，或手动点选四角。';
      return;
    }
    points.splice(0, points.length, ...corners);
    showPoints();
    status.textContent = '已自动标出四角和九宫格。请检查绿线是否贴合实物。';
  } catch (error) {
    status.textContent = `自动标点失败。${error.message}`;
  } finally {
    freeze.disabled = automatic.disabled = false;
  }
};

async function refresh() {
  if (frozen || requestPending) return;
  requestPending = true;
  try {
    const response = await fetch('/frame.jpg', {cache: 'no-store', signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    const next = await createImageBitmap(blob);
    if (frozen) { next.close(); return; }
    if (frame) frame.close();
    frame = next;
    frameBlob = blob;
    if (view.width !== next.width || view.height !== next.height) {
      view.width = next.width;
      view.height = next.height;
    }
    draw();
    lastFrameAt = Date.now();
    freeze.disabled = false;
    status.textContent = `${imageMode ? '保存的照片' : '相机实时预览'} · ${view.width} × ${view.height} · ${new Date().toLocaleTimeString()}`;
  } catch (error) {
    if (!frozen) {
      freeze.disabled = true;
      status.textContent = `取像失败，画面可能已过期。${error.message}`;
    }
  } finally {
    requestPending = false;
  }
}
setInterval(() => {
  if (imageMode && frame) return;
  if (!frozen && Date.now() - lastFrameAt > 3000) freeze.disabled = true;
  refresh();
}, 180);
refresh();
</script>
"""


def find_empty_board(image):
    """Return a single four-corner candidate supported by a full 3×3 grid."""
    height, width = image.shape[:2]
    dark = (image.max(axis=2) < 90).astype(np.uint8)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    closed[:int(0.42 * height)] = 0
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    target = np.float32([(0, 0), (299, 0), (299, 299), (0, 299)])
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour) / (width * height)
        if not 0.025 < area < 0.24:
            continue
        quad = cv2.approxPolyDP(contour, 0.019 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        diagonal = quad.sum(axis=1)
        other_diagonal = quad[:, 1] - quad[:, 0]
        order = [diagonal.argmin(), other_diagonal.argmin(), diagonal.argmax(), other_diagonal.argmax()]
        if len(set(order)) != 4:
            continue
        corners = quad[order]
        # Reject partial boards clipped by the image or the search area.
        if (corners.min(axis=0) <= (3, int(0.42 * height) + 2)).any():
            continue
        if (corners.max(axis=0) >= (width - 4, height - 4)).any():
            continue
        transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
        square = cv2.warpPerspective(dark, transform, (300, 300), flags=cv2.INTER_NEAREST)
        columns = square[15:-15, :].mean(axis=0)
        rows = square[:, 15:-15].mean(axis=1)
        # After rectification the outer frame and the four internal lines should be continuous.
        bands = [slice(0, 15), slice(88, 113), slice(188, 213), slice(-15, None)]
        if not all(profile[band].max() >= 0.74 for profile in (columns, rows) for band in bands):
            continue
        centers = square[np.ix_([50, 150, 250], [50, 150, 250])]
        if square.mean() >= 0.42 or centers.any():
            continue
        color_range = image.max(axis=2) - image.min(axis=2)
        colored = cv2.warpPerspective((color_range > 55).astype(np.uint8), transform,
                                      (300, 300), flags=cv2.INTER_NEAREST)
        if all(colored[y-24:y+24, x-24:x+24].mean() < 0.1
               for y in (50, 150, 250) for x in (50, 150, 250)):
            candidates.append(corners.tolist())
    return candidates[0] if len(candidates) == 1 else []


class PreviewHandler(BaseHTTPRequestHandler):
    timeout = 4.0

    def log_message(self, *_):
        pass

    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", self.server.page)
        elif self.path == "/frame.jpg":
            frame = self.server.image
            if frame is None:
                # Let the page remain available while the device handles a frame request.
                if not self.server.camera_lock.acquire(timeout=1.0):
                    self.send_error(503, "Camera busy")
                    return
                try:
                    ok, frame = self.server.camera.read()
                finally:
                    self.server.camera_lock.release()
                if not ok or frame is None:
                    self.reply(503, "text/plain; charset=utf-8", "相机未返回图像。".encode("utf-8"))
                    return
                if not self.server.raw:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 87])
            if ok:
                self.reply(200, "image/jpeg", jpeg.tobytes())
            else:
                self.send_error(503)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/corners":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 1_000_000:
            self.send_error(400)
            return
        data = np.frombuffer(self.rfile.read(length), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None or image.shape[0] * image.shape[1] > 2_100_000:
            self.send_error(400)
            return
        result = json.dumps({"corners": find_empty_board(image)}).encode("utf-8")
        self.reply(200, "application/json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/video18")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--raw", action="store_true", help="do not rotate the live camera image")
    parser.add_argument("--game-size", action="store_true", help="use the chess program's 1280x720 camera request")
    parser.add_argument("--image", type=Path, help="use a saved image in its existing orientation")
    parser.add_argument("--roi", type=float, nargs=4, default=[.37, .54, .58, .95],
                        metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    parser.add_argument("--corners", type=int, nargs=8, default=[], metavar="PIXEL",
                        help="calibrated x y pairs in top-left, top-right, bottom-right, bottom-left order")
    args = parser.parse_args()
    xmin, ymin, xmax, ymax = args.roi
    if not (0 <= xmin < xmax <= 1 and 0 <= ymin < ymax <= 1):
        parser.error("ROI must satisfy 0 <= min < max <= 1 on both axes")

    with ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        server.raw = args.raw
        server.image = server.camera = None
        server.camera_lock = Lock()
        try:
            if args.image:
                if not args.image.is_file():
                    parser.error("image file does not exist")
                server.image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
                if server.image is None:
                    parser.error("could not read the image file")
            else:
                occupied = subprocess.run(["fuser", args.device], capture_output=True, timeout=3)
                if occupied.returncode != 1 or occupied.stderr.strip():
                    parser.error(f"camera is busy or could not be checked: {args.device}")
                server.camera = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
                if not server.camera.isOpened():
                    parser.error(f"could not open {args.device}")
                if args.game_size:
                    server.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    server.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                else:
                    server.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    server.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    server.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    server.camera.set(cv2.CAP_PROP_FPS, 30)
                server.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            corners = list(zip(args.corners[::2], args.corners[1::2]))
            server.page = PAGE.replace("__ROI__", str(args.roi)).replace(
                "__CORNERS__", json.dumps(corners)
            ).replace(
                "__IMAGE_MODE__", "true" if args.image else "false"
            ).encode("utf-8")
            print(f"Board preview: http://127.0.0.1:{args.port}/ (Ctrl+C to stop)", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if server.camera is not None and server.camera_lock.acquire(timeout=1.0):
                try:
                    server.camera.release()
                finally:
                    server.camera_lock.release()


if __name__ == "__main__":
    main()
