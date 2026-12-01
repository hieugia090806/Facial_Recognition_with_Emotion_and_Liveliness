import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { Image, Camera, Upload, UserPlus } from "lucide-react";
import { SampleLab } from "./SampleLab";
import { UploadPreview, WebcamPreview } from "./MediaPreview";
import { Enrollment } from "./Enrollment";

const sources = [
  { id: "sample", label: "Sample", icon: Image },
  { id: "webcam", label: "Webcam", icon: Camera },
  { id: "upload", label: "Upload", icon: Upload },
  { id: "enroll", label: "Enroll & People", icon: UserPlus },
] as const;

type Source = (typeof sources)[number]["id"];

export function Demo() {
  const [source, setSource] = useState<Source>("sample");
  const [version, setVersion] = useState(0);
  const tabRefs = useRef<Partial<Record<Source, HTMLButtonElement | null>>>({});

  useEffect(() => {
    function enter() {
      setSource("sample");
      setVersion((value) => value + 1);
      requestAnimationFrame(() => document.getElementById("demo-heading")?.focus({ preventScroll: true }));
    }
    window.addEventListener("enter-demo", enter);
    return () => window.removeEventListener("enter-demo", enter);
  }, []);

  function switchSource(next: Source) {
    setSource(next);
  }

  function showSample() {
    switchSource("sample");
    tabRefs.current.sample?.focus();
  }

  function onTabKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const last = sources.length - 1;
    const positions: Record<string, number> = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
    };
    const nextIndex = positions[event.key];
    if (nextIndex === undefined) return;
    event.preventDefault();
    const next = sources[nextIndex];
    if (!next) return;
    switchSource(next.id);
    tabRefs.current[next.id]?.focus();
  }

  return (
    <section className="demo shell" id="demo" tabIndex={-1} aria-labelledby="demo-heading">
      <div className="section-intro">
        <h2 id="demo-heading" tabIndex={-1}>Interactive demo</h2>
        <p>Run a sample to see how each check contributes to the result.</p>
      </div>

      <div className="demo-console" data-ui>
        <div className="source-bar">
          <div className={`source-tabs active-${source}`} role="tablist" aria-label="Input source">
            {sources.map(({ id, label, icon: Icon }, index) => (
              <button
                type="button"
                key={id}
                id={`source-${id}`}
                role="tab"
                aria-controls={`panel-${id}`}
                aria-selected={source === id}
                tabIndex={source === id ? 0 : -1}
                ref={(node) => { tabRefs.current[id] = node; }}
                onClick={() => switchSource(id)}
                onKeyDown={(event) => onTabKey(event, index)}
              >
                <Icon size={17} aria-hidden="true" /> {label}
              </button>
            ))}
          </div>
        </div>

        <div role="tabpanel" id={`panel-${source}`} aria-labelledby={`source-${source}`}>
          {source === "sample" ? (
            <SampleLab key={version} />
          ) : (
            <div className="media-workspace">
              {source === "webcam" ? <WebcamPreview onSample={showSample} />
                : source === "upload" ? <UploadPreview onSample={showSample} />
                  : <Enrollment />}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
