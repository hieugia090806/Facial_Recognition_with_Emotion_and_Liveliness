import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Camera,
  Check,
  CircleAlert,
  FileImage,
  LockKeyhole,
  RotateCcw,
  ScanFace,
  ShieldCheck,
  Square,
  Upload,
  X,
} from "lucide-react";
import { identityLabel } from "./analysis";
import type { AnalysisResult } from "./analysis";
import { API_BASE_URL, postImage } from "./api/client";
import { mapVerifyResponse } from "./api/recognition";
import type { VerifyResponse } from "./api/types";

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const LIVE_FRAME_INTERVAL_MS = 300;

type StreamFrameResponse = VerifyResponse & {
  status: "VERIFIED" | "NOT FOUND" | "SPOOF" | "NO FACE" | "CHECKING" | string;
  details?: VerifyResponse["details"] & { frames?: number; agree?: number };
  check_in?: {
    logged: boolean;
    timestamp?: string;
    identity_id?: string;
    name?: string;
    last_check_in?: string | null;
  } | null;
};

type CheckInInfo = NonNullable<StreamFrameResponse["check_in"]>;

type StreamProgress = { frames: number; agree: number };

type StreamStatus = StreamFrameResponse["status"] | undefined;

function usePageExit(release: () => void, reset: () => void) {
  const handlers = useRef({ release, reset });
  useEffect(() => { handlers.current = { release, reset }; }, [release, reset]);
  useEffect(() => {
    const leave = () => {
      handlers.current.release();
      handlers.current.reset();
    };
    window.addEventListener("pagehide", leave);
    return () => {
      window.removeEventListener("pagehide", leave);
      handlers.current.release();
    };
  }, []);
}

function EmptyPreview({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return <div className="preview-empty">{icon}<p>{children}</p></div>;
}

function PreviewNotice({
  error,
  onSample,
  children,
}: {
  error?: string;
  onSample: () => void;
  children?: ReactNode;
}) {
  return (
    <div className="media-notice">
      {error && <p className="media-error" role="alert"><CircleAlert size={17} aria-hidden="true" />{error}</p>}
      <div className="media-notice-row">
        <div>
          <strong>AI analysis</strong>
          <p>{children ?? "Images and captured frames are sent to the local FastAPI backend only when you run analysis."}</p>
        </div>
        <button className="button button--secondary" type="button" onClick={onSample}>Try a sample</button>
      </div>
    </div>
  );
}

function captureVideoFrame(video: HTMLVideoElement): Promise<Blob> {
  if (!video.videoWidth || !video.videoHeight) {
    return Promise.reject(new Error("The video is not ready yet. Wait for the preview, then try again."));
  }

  const maxDimension = 1600;
  const scale = Math.min(1, maxDimension / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const context = canvas.getContext("2d");
  if (!context) return Promise.reject(new Error("Could not prepare the image for AI analysis."));

  // Keep the frame unmirrored so normalized face coordinates match the original image.
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => blob ? resolve(blob) : reject(new Error("Could not capture a frame from the camera.")),
      "image/jpeg",
      0.85,
    );
  });
}

function waitForNextFrameInterval(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    const abort = () => {
      window.clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      reject(new DOMException("The live analysis was stopped.", "AbortError"));
    };
    if (signal.aborted) abort();
    else signal.addEventListener("abort", abort, { once: true });
  });
}

function closeStreamSession(session: string) {
  // Best-effort cleanup; the backend session must be closed when its camera stops.
  void fetch(`${API_BASE_URL}/api/stream/${encodeURIComponent(session)}`, {
    method: "DELETE",
    keepalive: true,
  }).catch(() => undefined);
}

type StageSize = { width: number; height: number };

function FaceOverlay({
  stage,
  result,
  mediaWidth,
  mediaHeight,
}: {
  stage: HTMLDivElement | null;
  result?: AnalysisResult;
  mediaWidth: number;
  mediaHeight: number;
}) {
  const [size, setSize] = useState<StageSize>();
  const box = result?.kind === "face" ? result.face.bounds : undefined;
  const liveness = result?.kind === "face" ? result.liveness?.status : undefined;

  useEffect(() => {
    if (!stage || !mediaWidth || !mediaHeight) return;
    const fit = (width: number, height: number) => {
      if (!width || !height) return;
      const scale = Math.min(width / mediaWidth, height / mediaHeight);
      setSize({ width: mediaWidth * scale, height: mediaHeight * scale });
    };
    fit(stage.clientWidth, stage.clientHeight);
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) fit(entry.contentRect.width, entry.contentRect.height);
    });
    observer.observe(stage);
    return () => observer.disconnect();
  }, [stage, mediaWidth, mediaHeight]);

  if (!box || !size) return null;
  const tone = liveness === "spoof" ? " face-box--alert"
    : liveness === "live" ? "" : " face-box--warning";
  const label = result ? identityLabel(result) : "Face detected";
  const percent = (value: number) => `${value * 100}%`;

  return (
    <div
      className="overlay-frame"
      aria-hidden="true"
      style={{
        position: "absolute",
        left: "50%",
        top: "50%",
        width: size.width,
        height: size.height,
        transform: "translate(-50%, -50%)",
        pointerEvents: "none",
      }}
    >
      <div className={`face-box${tone}`} style={{
        left: percent(box.x),
        top: percent(box.y),
        width: percent(box.width),
        height: percent(box.height),
      }}>
        <i /><i /><i /><i />
        <span className="face-box-label">{label}</span>
      </div>
      {result?.kind === "face" && result.face.landmarks?.map((point) => (
        <span className="landmark" key={`${point.x}:${point.y}`} style={{ left: percent(point.x), top: percent(point.y) }} />
      ))}
    </div>
  );
}

function AnalysisResults({
  result,
  busy,
  error,
  mode,
  streamStatus,
  streamProgress,
  checkIn,
}: {
  result?: AnalysisResult;
  busy: boolean;
  error?: string;
  mode: "live-stream" | "single-frame";
  streamStatus?: StreamStatus;
  streamProgress?: StreamProgress;
  checkIn?: CheckInInfo | null;
}) {
  const noFace = result?.kind === "no-face";
  const live = result?.kind === "face" && result.liveness?.status === "live";
  const rawLiveness = result?.kind === "face" ? result.liveness?.status : undefined;
  const liveness = noFace ? "Not evaluated"
    : !result ? "—"
    : mode === "single-frame"
      ? rawLiveness === "live" ? "Frame classified as live · presence not verified"
        : rawLiveness === "spoof" ? "Spoof signal detected in this frame"
        : "Not verified from a single frame"
      : rawLiveness === "live" ? "Liveness passed"
        : rawLiveness === "spoof" ? "Spoof detected"
        : "Inconclusive";
  const identity = noFace ? "Not evaluated"
    : !result ? "—"
    : live ? identityLabel(result) : "Identity withheld";
  const expression = noFace ? "Not evaluated"
    : !result ? "—"
    : live ? result.expression?.label ?? "Unavailable" : "Not evaluated";
  const values = [liveness, identity, expression];
  const context = busy ? "Sending frame to AI backend…"
    : mode === "live-stream" && streamStatus === "CHECKING"
      ? `Checking liveness · ${streamProgress?.frames ?? 0} frames · ${streamProgress?.agree ?? 0} agree`
      : mode === "live-stream" && streamStatus
        ? `Live model results · ${streamStatus}`
        : result ? "Real model results" : "Ready to run AI analysis";

  return (
    <section className="results media-results" aria-label="AI analysis results">
      <h3>Analysis results</h3>
      <p className="results-context" role="status">{context}</p>
      {error && <p className="media-error" role="alert"><CircleAlert size={16} />{error}</p>}
      <div className="detection">{result ? (noFace ? "No face detected" : "Face detected") : streamStatus === "CHECKING" ? "Collecting frames for liveness check" : "Awaiting face detection"}</div>
      {result?.kind === "face" && result.face.near_frame_edge && !live && (
        <p role="status">Liveness was inconclusive near the edge. Include the whole face with space on all sides.</p>
      )}
      <dl className="result-rows">
        {["Liveness check", "Identity match", "Expression estimate"].map((title, index) => {
          const Icon = index === 0 ? ShieldCheck : index === 1 ? LockKeyhole : Check;
          const visible = !!result && !busy;
          const positive = visible && (index === 0 ? mode === "live-stream" && live : index === 1 ? live && identity !== "Unknown" : live && expression !== "Unavailable");
          const warning = visible && index === 0 && rawLiveness === "spoof";
          return (
            <div className="result-row" key={title}>
              <dt>{title}</dt>
              <dd>
                <strong className={`reading${positive ? " mint" : warning ? " warm" : ""}`}>
                  {visible && <Icon size={16} aria-hidden="true" />}{visible ? values[index] : "—"}
                </strong>
              </dd>
            </div>
          );
        })}
      </dl>
      {checkIn && (
        <p className="results-context" role="status">
          {checkIn.logged
            ? `Attendance recorded${checkIn.name ? ` for ${checkIn.name}` : ""}${checkIn.timestamp ? ` · ${new Date(checkIn.timestamp).toLocaleTimeString()}` : ""}.`
            : `Already checked in${checkIn.name ? `: ${checkIn.name}` : ""}. Cooldown is active.`}
        </p>
      )}
    </section>
  );
}

type CameraState = "off" | "starting" | "on";
const cameraErrors: Record<string, string> = {
  NotAllowedError: "Camera access was denied. Allow access in your browser settings or try a sample.",
  NotFoundError: "No camera was found. Connect a camera or try a sample.",
  NotReadableError: "The camera is unavailable or in use. Close other camera apps and try again.",
  AbortError: "The camera could not start. Try again or try a sample.",
  SecurityError: "Camera access is blocked. Open the demo on HTTPS or localhost, or try a sample.",
  OverconstrainedError: "No camera supports the requested settings. Try a sample.",
};

export function WebcamPreview({ onSample }: { onSample: () => void }) {
  const stream = useRef<MediaStream | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const request = useRef(0);
  const streamAbort = useRef<AbortController | null>(null);
  const sessionRef = useRef<string | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<CameraState>("off");
  const [error, setError] = useState<string>();
  const [result, setResult] = useState<AnalysisResult>();
  const [streaming, setStreaming] = useState(false);
  const [streamStatus, setStreamStatus] = useState<StreamStatus>();
  const [streamProgress, setStreamProgress] = useState<StreamProgress>();
  const [checkIn, setCheckIn] = useState<CheckInInfo | null>(null);

  function stopLiveAnalysis(clearResult = false) {
    const session = sessionRef.current;
    sessionRef.current = null;
    streamAbort.current?.abort();
    streamAbort.current = null;
    if (session) closeStreamSession(session);
    setStreaming(false);
    setStreamStatus(undefined);
    setStreamProgress(undefined);
    setCheckIn(null);
    if (clearResult) setResult(undefined);
  }

  function release() {
    request.current++;
    stopLiveAnalysis(true);
    stream.current?.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    stream.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }

  usePageExit(release, () => setState("off"));
  useEffect(() => {
    const section = document.getElementById("demo");
    if (!section) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry && !entry.isIntersecting) { release(); setState("off"); }
    });
    observer.observe(section);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (state === "on" && videoRef.current) videoRef.current.srcObject = stream.current;
  }, [state]);

  async function startCamera() {
    setError(undefined);
    setResult(undefined);
    setStreamStatus(undefined);
    setCheckIn(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access requires a supported browser on HTTPS or localhost. Try a sample.");
      return;
    }

    const id = ++request.current;
    setState("starting");
    try {
      const incoming = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      if (id !== request.current) {
        incoming.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.current = incoming;
      incoming.getVideoTracks().forEach((track) => {
        track.onended = () => {
          release();
          setState("off");
          setError("Camera disconnected. Reconnect it or try a sample.");
        };
      });
      setState("on");
    } catch (cause) {
      if (id !== request.current) return;
      setState("off");
      setError(cameraErrors[cause instanceof Error ? cause.name : ""] ?? "The camera could not start. Check the connection or try a sample.");
    }
  }

  async function runLiveStream(session: string, controller: AbortController) {
    const { signal } = controller;
    try {
      while (!signal.aborted && sessionRef.current === session) {
        const video = videoRef.current;
        if (!video || !video.videoWidth || !video.videoHeight) {
          await waitForNextFrameInterval(100, signal);
          continue;
        }

        // Keep an approximately 300 ms frame cadence without overlapping requests.
        const frameStartedAt = performance.now();
        const frame = await captureVideoFrame(video);
        const payload = await postImage<StreamFrameResponse>(
          `/api/stream/${encodeURIComponent(session)}/frame`,
          frame,
          signal,
        );
        if (signal.aborted || sessionRef.current !== session) break;

        setStreamStatus(payload.status);
        setStreamProgress({
          frames: payload.details?.frames ?? 0,
          agree: payload.details?.agree ?? 0,
        });

        if (payload.status !== "CHECKING") {
          setResult(mapVerifyResponse(payload));
          setCheckIn((previous) => {
            const next = payload.check_in ?? null;
            // Keep the first successful check-in visible even though later frames
            // correctly return logged=false during the cooldown period.
            if (previous?.logged && next && !next.logged && previous.identity_id === next.identity_id) return previous;
            return next;
          });
        }

        const elapsed = performance.now() - frameStartedAt;
        await waitForNextFrameInterval(Math.max(0, LIVE_FRAME_INTERVAL_MS - elapsed), signal);
      }
    } catch (cause) {
      if (!signal.aborted && sessionRef.current === session) {
        setError(cause instanceof Error ? cause.message : "Live analysis failed. Please try again.");
      }
    } finally {
      if (sessionRef.current === session) {
        sessionRef.current = null;
        streamAbort.current = null;
        setStreaming(false);
        closeStreamSession(session);
      }
    }
  }

  function startLiveAnalysis() {
    if (state !== "on" || sessionRef.current) return;
    setError(undefined);
    setStreamStatus("CHECKING");
    setStreamProgress({ frames: 0, agree: 0 });
    setCheckIn(null);
    const session = crypto.randomUUID();
    const controller = new AbortController();
    sessionRef.current = session;
    streamAbort.current = controller;
    setStreaming(true);
    void runLiveStream(session, controller);
  }

  function pauseLiveAnalysis() {
    stopLiveAnalysis(false);
  }

  function stopCamera() {
    release();
    setState("off");
    setError(undefined);
    setStreamStatus(undefined);
    setResult(undefined);
  }

  return (
    <>
      <div ref={stageRef} className="preview-stage media-preview-stage" style={{ position: "relative" }}>
        {state === "on" ? (
          <video ref={videoRef} autoPlay muted playsInline aria-label="Local webcam preview" onError={() => {
            release();
            setState("off");
            setError("The camera preview could not be displayed. Try restarting it or try a sample.");
          }} />
        ) : (
          <EmptyPreview icon={<Camera size={30} aria-hidden="true" />}>
            {state === "starting" ? "Waiting for camera access…" : "Camera preview is off"}
          </EmptyPreview>
        )}
        {state === "on" && videoRef.current && result?.kind === "face" && (
          <FaceOverlay stage={stageRef.current} result={result} mediaWidth={videoRef.current.videoWidth} mediaHeight={videoRef.current.videoHeight} />
        )}
      </div>
      <div className="preview-controls">
        <span className={state === "on" ? "camera-status camera-status--on" : "camera-status"} role="status">
          {state === "on" ? "Camera on" : state === "starting" ? "Requesting camera access" : "Camera off"}
        </span>
        {state === "off" ? (
          <button type="button" className="button button--primary" onClick={() => void startCamera()}><Camera size={16} aria-hidden="true" /> Start camera</button>
        ) : (
          <div className="upload-buttons">
            {streaming ? (
              <button type="button" className="button button--primary" onClick={pauseLiveAnalysis}><Square size={15} aria-hidden="true" /> Pause live analysis</button>
            ) : (
              <button type="button" className="button button--primary" onClick={startLiveAnalysis}><ScanFace size={16} aria-hidden="true" /> Start live check-in</button>
            )}
            <button type="button" className="button button--secondary" onClick={stopCamera}><Square size={15} aria-hidden="true" /> Stop camera</button>
          </div>
        )}
      </div>
      <AnalysisResults
        result={result}
        busy={false}
        error={error}
        mode="live-stream"
        streamStatus={streamStatus}
        streamProgress={streamProgress}
        checkIn={checkIn}
      />
      <PreviewNotice onSample={onSample}>
        Webcam frames are sent to the live-session endpoint about every 300 ms, one request at a time. This is the live check-in flow and can record attendance automatically when an enrolled identity is verified.
      </PreviewNotice>
    </>
  );
}

const extensions = { jpg: "image", jpeg: "image", png: "image", webp: "image", mp4: "video", webm: "video" } as const;
const mimeTypes = {
  "image/jpeg": "image", "image/png": "image", "image/webp": "image", "video/mp4": "video", "video/webm": "video",
} as const;

type MediaType = "image" | "video";
type LocalMedia = { url: string; name: string; type: MediaType; file: File };

export function UploadPreview({ onSample }: { onSample: () => void }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const chooseRef = useRef<HTMLButtonElement>(null);
  const urlRef = useRef<string | null>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const analysisAbort = useRef<AbortController | null>(null);
  const [media, setMedia] = useState<LocalMedia>();
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [result, setResult] = useState<AnalysisResult>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  function release() {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = null;
    analysisAbort.current?.abort();
    analysisAbort.current = null;
  }

  usePageExit(release, () => setMedia(undefined));
  useEffect(() => () => analysisAbort.current?.abort(), []);

  function removeFile() {
    release();
    setMedia(undefined);
    setDimensions({ width: 0, height: 0 });
    setResult(undefined);
    setError(undefined);
    setBusy(false);
    if (inputRef.current) inputRef.current.value = "";
  }

  function chooseFile(file?: File) {
    if (!file) return;
    removeFile();
    const extension = file.name.split(".").pop()?.toLowerCase();
    const type = mimeTypes[file.type as keyof typeof mimeTypes]
      ?? (extension && extensions[extension as keyof typeof extensions]);

    if (!type || file.size === 0) {
      setError("Choose a non-empty JPG, PNG, WebP, MP4 or WebM file.");
      return;
    }
    if (type === "image" && file.size > MAX_IMAGE_BYTES) {
      setError("The image is larger than 10 MB. Choose a smaller image.");
      return;
    }

    const url = URL.createObjectURL(file);
    urlRef.current = url;
    setMedia({ url, name: file.name, type, file });
  }

  function decodeFailed(url: string) {
    if (url !== urlRef.current) return;
    removeFile();
    setError("This file couldn’t be displayed. Try a different file or try a sample.");
  }

  async function analyzeMedia() {
    if (!media) return;
    analysisAbort.current?.abort();
    const controller = new AbortController();
    analysisAbort.current = controller;
    setBusy(true);
    setError(undefined);
    setResult(undefined);
    try {
      const image = media.type === "image"
        ? media.file
        : await captureVideoFrame(videoRef.current as HTMLVideoElement);
      const analysis = await postImage<VerifyResponse>("/api/verify", image, controller.signal);
      if (!controller.signal.aborted) setResult(mapVerifyResponse(analysis));
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "Media analysis failed. Please try again.");
    } finally {
      if (analysisAbort.current === controller) {
        analysisAbort.current = null;
        setBusy(false);
      }
    }
  }

  return (
    <>
      <div ref={stageRef} className="preview-stage media-preview-stage" style={{ position: "relative" }} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); chooseFile(e.dataTransfer.files[0]); }}>
        {media?.type === "image" && (
          <img
            key={media.url}
            ref={imageRef}
            src={media.url}
            alt="Preview of the selected image"
            onLoad={() => setDimensions({ width: imageRef.current?.naturalWidth ?? 0, height: imageRef.current?.naturalHeight ?? 0 })}
            onError={() => decodeFailed(media.url)}
          />
        )}
        {media?.type === "video" && (
          <video
            key={media.url}
            ref={videoRef}
            src={media.url}
            controls
            playsInline
            preload="metadata"
            aria-label="Preview of the selected video"
            onLoadedMetadata={() => setDimensions({ width: videoRef.current?.videoWidth ?? 0, height: videoRef.current?.videoHeight ?? 0 })}
            onError={() => decodeFailed(media.url)}
          />
        )}
        {!media && <EmptyPreview icon={<FileImage size={30} aria-hidden="true" />}>Drop an image or video here, or choose a file</EmptyPreview>}
        {media && result?.kind === "face" && dimensions.width > 0 && (
          <FaceOverlay stage={stageRef.current} result={result} mediaWidth={dimensions.width} mediaHeight={dimensions.height} />
        )}
      </div>
      <div className="preview-controls upload-controls">
        <div className="upload-copy">
          {media && <strong className="filename" title={media.name}>{media.name}</strong>}
          <p id="upload-formats">JPG, PNG, WebP, MP4 or WebM</p>
        </div>
        <input
          ref={inputRef}
          className="visually-hidden-file"
          type="file"
          tabIndex={-1}
          accept=".jpg,.jpeg,.png,.webp,.mp4,.webm"
          aria-label="Upload an image or video"
          aria-describedby="upload-formats"
          onChange={e => chooseFile(e.target.files?.[0])}
        />
        <div className="upload-buttons">
          {media && <button type="button" className="button button--secondary" onClick={() => { removeFile(); chooseRef.current?.focus(); }}><X size={16} aria-hidden="true" /> Remove</button>}
          <button ref={chooseRef} type="button" className="button button--primary" aria-describedby="upload-formats" onClick={() => inputRef.current?.click()}>
            {media ? <RotateCcw size={16} aria-hidden="true" /> : <Upload size={16} aria-hidden="true" />}
            {media ? "Replace file" : "Choose file"}
          </button>
          {media && <button type="button" className="button button--primary" disabled={busy || (media.type === "video" && !dimensions.width)} onClick={() => void analyzeMedia()}>
            <ScanFace size={16} aria-hidden="true" />{busy ? "Analyzing…" : media.type === "video" ? "Analyze current frame" : "Run AI analysis"}
          </button>}
        </div>
      </div>
      <AnalysisResults result={result} busy={busy} error={error} mode="single-frame" />
      <PreviewNotice onSample={onSample}>
        Uploaded images and selected video frames use the single-image verify endpoint. A single frame cannot prove physical liveness; the liveness label is therefore shown as a frame-level model prediction only. Upload analysis does not create attendance records.
      </PreviewNotice>
    </>
  );
}
