import { useEffect, useRef, useState } from "react";
import { readBoardFrames } from "./mjpeg";

type CameraFrame = HTMLImageElement | HTMLVideoElement;
type CameraState = "off" | "starting" | "on" | "error";

export function frameSize(frame: CameraFrame) {
  return frame instanceof HTMLVideoElement
    ? { width: frame.videoWidth, height: frame.videoHeight }
    : { width: frame.naturalWidth, height: frame.naturalHeight };
}

function openCamera(
  video: HTMLVideoElement, image: HTMLImageElement, facing: "user" | "environment",
  setBoard: (board: boolean) => void, setState: (state: CameraState) => void, setError: (error: string) => void,
) {
  const lifetime = new AbortController();
  const statusRequest = new AbortController();
  const statusTimeout = window.setTimeout(() => statusRequest.abort(), 3000);
  let stream: MediaStream | undefined;
  let watchdog: number | undefined;
  let loadingURL: string | undefined;
  let latest: Blob | undefined;

  function stop() {
    lifetime.abort();
    statusRequest.abort();
    window.clearTimeout(statusTimeout);
    window.clearTimeout(watchdog);
    image.onload = image.onerror = null;
    image.removeAttribute("src");
    if (loadingURL) URL.revokeObjectURL(loadingURL);
    loadingURL = undefined;
    latest = undefined;
    video.srcObject = null;
    stream?.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
  }
  function fail(message: string) {
    if (lifetime.signal.aborted) return;
    stop();
    setError(message);
    setState("error");
  }
  function showFrame(jpeg: Blob) {
    if (lifetime.signal.aborted) return;
    if (loadingURL) {
      latest = jpeg;
      return;
    }
    loadingURL = URL.createObjectURL(jpeg);
    image.src = loadingURL;
  }

  setError("");
  setState("starting");
  (async () => {
    let board = false;
    try {
      const status = await fetch("/api/board-camera/status", { signal: statusRequest.signal, cache: "no-store" });
      board = status.ok && (await status.json()).available === true;
    } catch {
      // Servers without the RB3 endpoint use this browser's camera.
    } finally {
      window.clearTimeout(statusTimeout);
    }
    if (lifetime.signal.aborted) return;
    setBoard(board);

    if (board) {
      let first = true;
      watchdog = window.setTimeout(() => fail("Camera RB3 chưa gửi hình. Kiểm tra kết nối rồi mở lại."), 18000);
      image.onerror = () => fail("Không đọc được hình từ camera RB3. Kiểm tra camera rồi mở lại.");
      image.onload = () => {
        if (lifetime.signal.aborted || !loadingURL) return;
        URL.revokeObjectURL(loadingURL);
        loadingURL = undefined;
        if (first && image.naturalWidth && image.naturalHeight) {
          first = false;
          setState("on");
        }
        window.clearTimeout(watchdog);
        watchdog = window.setTimeout(() => fail("Camera RB3 đã ngừng gửi hình. Kiểm tra kết nối rồi mở lại."), 10000);
        if (latest) {
          const next = latest;
          latest = undefined;
          showFrame(next);
        }
      };
      try {
        await readBoardFrames(lifetime.signal, showFrame);
      } catch {
        // Unexpected EOF and read failures both mean the live preview has stopped.
      }
      fail("Mất kết nối camera RB3. Kiểm tra camera rồi mở lại.");
      return;
    }

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        fail("Trình duyệt này không mở được camera.");
        return;
      }
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: facing },
        audio: false,
      });
      if (lifetime.signal.aborted) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      for (const track of stream.getVideoTracks()) {
        track.onended = () => fail("Mất kết nối camera. Kiểm tra camera rồi mở lại.");
      }
      video.srcObject = stream;
      await video.play();
      if (!lifetime.signal.aborted) setState("on");
    } catch (e) {
      const name = (e as { name?: string }).name;
      fail(
        name === "NotAllowedError"
          ? "Chưa được phép dùng camera. Cho phép camera trong trình duyệt rồi thử lại."
          : name === "NotFoundError"
            ? "Không tìm thấy camera trên máy này. Có thể tải ảnh lên thay vì chụp."
            : name === "NotReadableError"
              ? "Camera đang được ứng dụng khác dùng. Đóng ứng dụng đó rồi thử lại."
              : `Không mở được camera (${name ?? "lỗi"}).`,
      );
    }
  })();
  return stop;
}

/** Keep a camera session only while this view is enabled and its document is visible. */
export function useCamera(on: boolean, facing: "user" | "environment" = "user") {
  const videoRef = useRef<HTMLVideoElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const [board, setBoard] = useState(false);
  const [state, setState] = useState<CameraState>("off");
  const [error, setError] = useState("");

  useEffect(() => {
    const video = videoRef.current;
    const image = imageRef.current;
    if (!on || !video || !image) {
      setState("off");
      return;
    }
    let stop: (() => void) | undefined;
    const suspend = () => {
      stop?.();
      stop = undefined;
      setState("off");
    };
    const sync = () => {
      if (document.hidden) suspend();
      else if (!stop) stop = openCamera(video, image, facing, setBoard, setState, setError);
    };
    document.addEventListener("visibilitychange", sync);
    window.addEventListener("pagehide", suspend);
    window.addEventListener("pageshow", sync);
    sync();
    return () => {
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pagehide", suspend);
      window.removeEventListener("pageshow", sync);
      stop?.();
    };
  }, [on, facing]);

  const frame = () => (board ? imageRef.current : videoRef.current);
  return { videoRef, imageRef, board, frame, state, error };
}

export function grabFrame(frame: CameraFrame, maxSide = 1600): Promise<Blob | null> {
  const { width, height } = frameSize(frame);
  if (!width || !height) return Promise.resolve(null);
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const c = document.createElement("canvas");
  c.width = Math.round(width * scale);
  c.height = Math.round(height * scale);
  c.getContext("2d")!.drawImage(frame, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(b), "image/jpeg", 0.92));
}
