import { postImage } from "./api/client";
import { useEffect, useRef, useState } from "react";
import {
  Camera,
  Check,
  CircleAlert,
  RefreshCw,
  Trash2,
  UserPlus,
  Users,
  X,
} from "lucide-react";
import {
  enrollIdentity,
  getIdentities,
  removeIdentity,
} from "./api/enrollment";
import type { EnrollmentResponse, IdentityRecord } from "./api/enrollment";

const REQUIRED_FRAMES = 5;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

type CameraState = "off" | "starting" | "on";
type CapturedFrame = { blob: Blob; previewUrl: string; warning?: string };

const cameraErrors: Record<string, string> = {
  NotAllowedError: "Camera access was denied. Allow access in your browser settings.",
  NotFoundError: "No camera was found. Connect a camera and try again.",
  NotReadableError: "The camera is unavailable or in use by another application.",
  SecurityError: "Camera access requires HTTPS or localhost.",
};

function captureFrame(video: HTMLVideoElement): Promise<Blob> {
  if (!video.videoWidth || !video.videoHeight) {
    return Promise.reject(new Error("The camera is not ready yet. Wait for the preview and try again."));
  }

  const maxDimension = 1600;
  const scale = Math.min(1, maxDimension / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const context = canvas.getContext("2d");
  if (!context) return Promise.reject(new Error("Could not prepare the camera frame."));

  // Keep frames unmirrored to preserve the backend's normalized face coordinates.
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not capture a JPEG frame from the camera."));
        return;
      }
      if (blob.size > MAX_IMAGE_BYTES) {
        reject(new Error("The captured frame exceeds the 10 MB upload limit."));
        return;
      }
      resolve(blob);
    }, "image/jpeg", 0.88);
  });
}

function formatDate(value?: string | null) {
  if (!value) return "No check-in yet";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function Enrollment() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureRequest = useRef<AbortController | null>(null);
  const [checking, setChecking] = useState(false);
  const framesRef = useRef<CapturedFrame[]>([]);
  const [cameraState, setCameraState] = useState<CameraState>("off");
  const [frames, setFrames] = useState<CapturedFrame[]>([]);
  const [name, setName] = useState("");
  const [identities, setIdentities] = useState<IdentityRecord[]>([]);
  const [loadingPeople, setLoadingPeople] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<{ tone: "success" | "info"; text: string }>();
  const [lastEnrollment, setLastEnrollment] = useState<EnrollmentResponse>();

  useEffect(() => {
    framesRef.current = frames;
  }, [frames]);

  useEffect(() => {
    void refreshIdentities();
    return () => {
      captureRequest.current?.abort();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      framesRef.current.forEach((frame) => URL.revokeObjectURL(frame.previewUrl));
    };
  }, []);

  useEffect(() => {
    if (cameraState === "on" && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [cameraState]);

  async function refreshIdentities() {
    setLoadingPeople(true);
    try {
      const people = await getIdentities();
      setIdentities(people);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load registered people.");
    } finally {
      setLoadingPeople(false);
    }
  }

  async function startCamera() {
    setError(undefined);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access requires a supported browser on HTTPS or localhost.");
      return;
    }
    setCameraState("starting");
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = media;
      media.getVideoTracks().forEach((track) => {
        track.onended = () => {
          streamRef.current = null;
          setCameraState("off");
          setError("Camera disconnected. Restart the camera to continue enrollment.");
        };
      });
      setCameraState("on");
    } catch (cause) {
      setCameraState("off");
      setError(cameraErrors[cause instanceof Error ? cause.name : ""] ?? "The camera could not start. Check the connection and permissions.");
    }
  }

  function stopCamera() {
    captureRequest.current?.abort();
    setChecking(false);
    streamRef.current?.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraState("off");
  }

  async function capture() {
    const video = videoRef.current;
    if (!video || cameraState !== "on") return;
    if (frames.length >= REQUIRED_FRAMES || captureRequest.current) return;
    const request = new AbortController();
    captureRequest.current = request;
    setChecking(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const blob = await captureFrame(video);
      const { reason } = await postImage<{ reason: string | null }>("/api/enroll/check-frame", blob, request.signal);
      if (request.signal.aborted) return;
      const warning = !reason ? undefined : reason === "framing"
          ? "Liveness check failed with your face at the edge. Step back and center your whole face, leaving space on all sides."
          : reason === "no_face" ? "No face detected. Face the camera and try again."
          : "This frame did not pass liveness. Use even front lighting and capture a fresh frame.";
      if (warning) setError(warning);
      const nextFrame = { blob, previewUrl: URL.createObjectURL(blob), warning };
      setFrames((current) => {
        if (current.length >= REQUIRED_FRAMES) {
          URL.revokeObjectURL(nextFrame.previewUrl);
          return current;
        }
        return [...current, nextFrame];
      });
    } catch (cause) {
      if (!request.signal.aborted) setError(cause instanceof Error ? cause.message : "Could not capture this frame.");
    } finally {
      captureRequest.current = null;
      if (!request.signal.aborted) setChecking(false);
    }
  }

  function removeCapturedFrame(index: number) {
    setFrames((current) => {
      const removed = current[index];
      if (removed) URL.revokeObjectURL(removed.previewUrl);
      return current.filter((_, frameIndex) => frameIndex !== index);
    });
  }

  function clearFrames() {
    setFrames((current) => {
      current.forEach((frame) => URL.revokeObjectURL(frame.previewUrl));
      return [];
    });
    setLastEnrollment(undefined);
    setNotice(undefined);
    setError(undefined);
  }

  async function submitEnrollment() {
    const cleanName = name.trim();
    if (!cleanName) {
      setError("Enter the person's name before registering.");
      return;
    }
    if (cleanName.length > 80) {
      setError("The name must be 80 characters or fewer.");
      return;
    }
    if (frames.length !== REQUIRED_FRAMES) {
      setError(`Capture exactly ${REQUIRED_FRAMES} different frames before registering.`);
      return;
    }

    setSubmitting(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const response = await enrollIdentity(cleanName, frames.map((frame) => frame.blob));
      setLastEnrollment(response);

      if (response.status === "REGISTERED") {
        setName("");
        clearFrames();
        setLastEnrollment(response);
        setNotice({
          tone: "success",
          text: `${response.name || cleanName} was registered successfully${response.identity_id ? ` (ID ${response.identity_id})` : ""}. You can now test recognition in the Webcam tab.`,
        });
        await refreshIdentities();
      } else if (response.status === "USER ALREADY EXISTS") {
        setNotice({
          tone: "info",
          text: `${response.name || "This person"} already matches an enrolled identity${response.identity_id ? ` (ID ${response.identity_id})` : ""}. No duplicate profile was created.`,
        });
        await refreshIdentities();
      } else {
        const rejected = response.frames_rejected;
        const rejectedText = rejected
          ? ` Rejected: ${rejected.no_face ?? 0} without a face, ${rejected.spoof ?? 0} failed liveness.${rejected.framing ? ` ${rejected.framing} failed with a face near the edge. Center your whole face and leave space on all sides.` : ""}`
          : "";
        setError(`${response.message || "Enrollment failed. Capture clearer frames and try again."}${rejectedText}`);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Enrollment request failed.");
    } finally {
      setSubmitting(false);
    }
  }

  async function deletePerson(person: IdentityRecord) {
    const confirmed = window.confirm(`Remove ${person.name} (ID ${person.id})? This permanently deletes their registered face embedding.`);
    if (!confirmed) return;
    setDeletingId(person.id);
    setError(undefined);
    setNotice(undefined);
    try {
      await removeIdentity(person.id);
      setNotice({ tone: "success", text: `${person.name} was removed from the identity registry.` });
      await refreshIdentities();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not remove this identity.");
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <section className="enrollment-workspace" aria-label="Face enrollment and people registry" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))", gap: "1.25rem", padding: "1.25rem" }}>
      <div className="enrollment-panel" style={{ minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: ".65rem", marginBottom: ".4rem" }}>
          <UserPlus size={21} aria-hidden="true" />
          <h3 style={{ margin: 0 }}>Register a new person</h3>
        </div>
        <p className="sample-note">Check & capture sends one frame to the local backend for a face and liveness check. Capture five frames, then register to save the embedding.</p>

        <label htmlFor="enrollment-name" style={{ display: "block", fontWeight: 600, margin: "1rem 0 .4rem" }}>Person's name</label>
        <input
          id="enrollment-name"
          type="text"
          value={name}
          maxLength={80}
          autoComplete="name"
          placeholder="Enter full name"
          onChange={(event) => setName(event.target.value)}
          disabled={submitting}
          style={{ width: "100%", boxSizing: "border-box" }}
        />

        <div className="preview-stage media-preview-stage" style={{ position: "relative", marginTop: "1rem", minHeight: "230px" }}>
          {cameraState === "on" ? (
            <video ref={videoRef} autoPlay muted playsInline aria-label="Enrollment camera preview" />
          ) : (
            <div className="preview-empty">
              <Camera size={30} aria-hidden="true" />
              <p>{cameraState === "starting" ? "Requesting camera access…" : "Start the camera to capture enrollment frames"}</p>
            </div>
          )}
        </div>

        <div className="preview-controls" style={{ flexWrap: "wrap", gap: ".6rem" }}>
          <span className={cameraState === "on" ? "camera-status camera-status--on" : "camera-status"} role="status">
            {cameraState === "on" ? "Camera ready" : cameraState === "starting" ? "Starting camera" : "Camera off"}
          </span>
          {cameraState === "off" ? (
            <button type="button" className="button button--primary" onClick={() => void startCamera()} disabled={submitting}>
              <Camera size={16} /> Start camera
            </button>
          ) : (
            <div className="upload-buttons">
              <button type="button" className="button button--primary" onClick={() => void capture()} disabled={frames.length >= REQUIRED_FRAMES || submitting || checking}>
                <Camera size={16} /> {checking ? "Checking frame…" : "Check & capture frame"} ({frames.length}/{REQUIRED_FRAMES})
              </button>
              <button type="button" className="button button--secondary" onClick={stopCamera} disabled={submitting}>
                <X size={15} /> Stop camera
              </button>
            </div>
          )}
        </div>

        <div style={{ marginTop: "1rem" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: ".5rem", marginBottom: ".5rem" }}>
            <strong>Captured frames</strong>
            <span className="results-context">{frames.length} / {REQUIRED_FRAMES}</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${REQUIRED_FRAMES}, minmax(0, 1fr))`, gap: ".45rem" }}>
            {Array.from({ length: REQUIRED_FRAMES }, (_, index) => {
              const frame = frames[index];
              return (
                <div key={index} style={{ position: "relative", aspectRatio: "1", border: "1px solid var(--line, #b8c9c0)", borderRadius: ".55rem", overflow: "hidden", display: "grid", placeItems: "center", background: "var(--surface-muted, rgba(127,127,127,.08))" }}>
                  {frame ? (
                    <>
                      <img src={frame.previewUrl} alt={`Captured enrollment frame ${index + 1}`} title={frame.warning} style={{ width: "100%", height: "100%", objectFit: "contain" }} />
                      {frame.warning && <span className="camera-status" title={frame.warning} style={{ position: "absolute", bottom: 0 }}>Retake</span>}
                      <button type="button" aria-label={`Remove frame ${index + 1}`} onClick={() => removeCapturedFrame(index)} disabled={submitting} style={{ position: "absolute", top: ".2rem", right: ".2rem", display: "grid", placeItems: "center", width: "1.5rem", height: "1.5rem", borderRadius: "50%", border: 0, cursor: "pointer" }}><X size={13} /></button>
                    </>
                  ) : <span className="results-context">{index + 1}</span>}
                </div>
              );
            })}
          </div>
          <p className="sample-note" style={{ marginTop: ".6rem" }}>Capture one at a time: look straight, turn slightly left, turn slightly right, then make two small natural angle changes. Keep one face in frame and use steady lighting.</p>
        </div>

        <div className="lab-actions" style={{ flexWrap: "wrap" }}>
          <button type="button" className="button button--primary" onClick={() => void submitEnrollment()} disabled={submitting || frames.length !== REQUIRED_FRAMES || !name.trim()}>
            {submitting ? <RefreshCw size={16} className="spin" /> : <UserPlus size={16} />}
            {submitting ? "Registering…" : "Register person"}
          </button>
          <button type="button" className="button button--secondary" onClick={clearFrames} disabled={submitting || frames.length === 0}>
            <X size={15} /> Clear frames
          </button>
        </div>
        {error && <p className="media-error" role="alert"><CircleAlert size={16} /> {error}</p>}
        {notice && <p className="results-context" role="status" style={{ marginTop: ".8rem" }}>
          {notice.tone === "success" ? <Check size={16} aria-hidden="true" /> : <CircleAlert size={16} aria-hidden="true" />} {notice.text}
        </p>}
        {lastEnrollment?.frames_used !== undefined && (
          <p className="results-context">Backend accepted {lastEnrollment.frames_used} usable frame(s).</p>
        )}
      </div>

      <aside className="enrollment-panel" style={{ minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: ".75rem", marginBottom: ".4rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: ".65rem" }}>
            <Users size={21} aria-hidden="true" />
            <h3 style={{ margin: 0 }}>People registry</h3>
          </div>
          <button type="button" className="button button--secondary" onClick={() => void refreshIdentities()} disabled={loadingPeople || submitting || deletingId !== null} aria-label="Refresh people registry">
            <RefreshCw size={15} className={loadingPeople ? "spin" : ""} /> Refresh
          </button>
        </div>
        <p className="sample-note">Registered identities stored by the backend. These are the people the recognition model can match.</p>

        <div className="registry-summary" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", border: "1px solid var(--line, #b8c9c0)", borderRadius: ".7rem", padding: ".8rem 1rem", margin: "1rem 0" }}>
          <span>Registered people</span>
          <strong style={{ fontSize: "1.35rem", fontVariantNumeric: "tabular-nums" }}>{identities.length}</strong>
        </div>

        {loadingPeople && identities.length === 0 ? (
          <p className="results-context">Loading registered people…</p>
        ) : identities.length === 0 ? (
          <div className="preview-empty" style={{ minHeight: "180px" }}>
            <Users size={28} aria-hidden="true" />
            <p>No registered people yet. Capture five frames to add the first identity.</p>
          </div>
        ) : (
          <div style={{ display: "grid", gap: ".7rem" }}>
            {identities.map((person) => (
              <article key={person.id} className="identity-card" style={{ border: "1px solid var(--line, #b8c9c0)", borderRadius: ".75rem", padding: ".85rem", display: "grid", gap: ".4rem" }}>
                <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: ".5rem" }}>
                  <div style={{ minWidth: 0 }}>
                    <strong>{person.name}</strong>
                    <p className="results-context" style={{ margin: ".2rem 0 0" }}>ID: {person.id}{person.status ? ` · ${person.status}` : ""}</p>
                  </div>
                  <button type="button" className="button button--secondary" onClick={() => void deletePerson(person)} disabled={deletingId !== null || submitting} aria-label={`Remove ${person.name}`} title="Delete registered identity">
                    {deletingId === person.id ? <RefreshCw size={15} className="spin" /> : <Trash2 size={15} />}
                  </button>
                </div>
                <div className="results-context">Check-ins: {person.check_ins ?? 0}</div>
                <div className="results-context">Last check-in: {formatDate(person.last_check_in)}</div>
              </article>
            ))}
          </div>
        )}
      </aside>
    </section>
  );
}
