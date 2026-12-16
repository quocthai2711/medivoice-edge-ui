/** Reads the RB3 stream one bounded JPEG part at a time. Network chunks may split any part. */
export async function readBoardFrames(signal: AbortSignal, onFrame: (jpeg: Blob) => void) {
  const response = await fetch("/api/board-camera/stream.mjpg", {
    signal, cache: "no-store", headers: { Accept: "application/octet-stream" },
  });
  if (!response.ok || !response.body) throw new Error("Camera RB3 chưa gửi được hình.");
  const reader = response.body.getReader();
  const cancel = () => { void reader.cancel().catch(() => undefined); };
  signal.addEventListener("abort", cancel, { once: true });
  if (signal.aborted) cancel();
  const header = new Uint8Array(2048);
  const decoder = new TextDecoder();
  let headerBytes = 0;
  let jpeg: Uint8Array<ArrayBuffer> | null = null;
  let written = 0;
  try {
    while (!signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      let pos = 0;
      while (pos < value.length && !signal.aborted) {
        if (!jpeg) {
          if (headerBytes === header.length) throw new Error("Tiêu đề ảnh camera quá dài.");
          header[headerBytes++] = value[pos++]!;
          if (headerBytes < 4 || header[headerBytes - 1] !== 10 || header[headerBytes - 2] !== 13 ||
              header[headerBytes - 3] !== 10 || header[headerBytes - 4] !== 13) continue;
          const fields = decoder.decode(header.subarray(0, headerBytes));
          const length = Number(/^Content-Length:[ \t]*(\d+)[ \t]*\r?$/im.exec(fields)?.[1]);
          if (!/^Content-Type:[ \t]*image\/jpeg[ \t]*\r?$/im.test(fields) ||
              !Number.isSafeInteger(length) || length < 4 || length > 4 * 1024 * 1024) {
            throw new Error("Khung hình camera không hợp lệ.");
          }
          jpeg = new Uint8Array(length);
          written = 0;
          headerBytes = 0;
        } else {
          const size = Math.min(jpeg.length - written, value.length - pos);
          jpeg.set(value.subarray(pos, pos + size), written);
          pos += size;
          written += size;
          if (written === jpeg.length) {
            onFrame(new Blob([jpeg], { type: "image/jpeg" }));
            jpeg = null;
          }
        }
      }
    }
  } finally {
    signal.removeEventListener("abort", cancel);
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
