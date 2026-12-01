import { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, Info, LockKeyhole, ScanFace, ShieldCheck } from "lucide-react";
import { samples, identityLabel } from "./analysis";
import type { Sample } from "./analysis";
import { SampleFrame } from "./SampleFrame";

export const steps = ["Face detection", "Liveness check", "Identity match", "Expression estimate"] as const;
export function readings(sample: Sample) {
  const r = sample.result;
  if (r.kind === "no-face") return ["No face detected", "Not evaluated", "Not evaluated", "Not evaluated"];
  const live = r.liveness?.status === "live";
  return ["Face detected", live ? "Liveness passed" : "Spoof detected", live ? identityLabel(r) : "Identity hidden", live ? r.expression?.label ?? "Unknown" : "Expression not shown"];
}
function endStep(sample: Sample) {
  return sample.result.kind === "no-face" ? 1 : sample.result.liveness?.status === "live" ? 4 : 2;
}
function observed(sample: Sample, phase: number) {
  const r = sample.result;
  if (phase < 1) return undefined;
  if (r.kind === "no-face") return r;
  return {...r, liveness: phase >= 2 ? r.liveness : undefined, identity: phase >= 3 ? r.identity : undefined};
}
function useSequence() {
  const [phase, setPhase] = useState(0);
  const [busy, setBusy] = useState(false);
  const timers = useRef<number[]>([]);
  function clear() { timers.current.forEach(window.clearTimeout); timers.current = []; }
  useEffect(() => clear, []);
  function reset() { clear(); setPhase(0); setBusy(false); }
  function start(last: number) {
    clear(); setPhase(0); setBusy(true);
    for (let n = 1; n <= last; n++) timers.current.push(window.setTimeout(() => {
      setPhase(n);
      if (n === last) setBusy(false);
    }, n * 250));
  }
  return {phase, busy, reset, start};
}

export function SampleLab() {
  const [index, setIndex] = useState(0);
  const [direction, setDirection] = useState(1);
  const [compare, setCompare] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const trigger = useRef<HTMLElement | null>(null);
  const startPoint = useRef<{x:number;y:number} | null>(null);
  const panel = useRef<HTMLElement>(null);
  const selectors = useRef<(HTMLButtonElement | null)[]>([]);
  const [drag, setDrag] = useState(0);
  const seq = useSequence();
  const sample = samples[index] ?? samples[0];
  const values = readings(sample);
  const done = seq.phase >= endStep(sample);
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  function select(next:number, dir:number, focus=false) {
    const target = (next + samples.length) % samples.length;
    setDirection(dir); setIndex(target); setOpen(null); seq.reset();
    if (focus) selectors.current[target]?.focus();
  }
  function toggle(step:number, el:HTMLElement) {
    trigger.current = el; setOpen(open === step ? null : step);
  }
  useEffect(() => {
    if (open === null) return;
    const outside = (e:MouseEvent) => { if (!(e.target as Element).closest("[data-explain]")) setOpen(null); };
    const escape = (e:globalThis.KeyboardEvent) => { if(e.key === "Escape"){setOpen(null); trigger.current?.focus();} };
    document.addEventListener("click",outside); document.addEventListener("keydown",escape);
    return () => {document.removeEventListener("click",outside); document.removeEventListener("keydown",escape);};
  },[open]);
  function switchView(next:boolean) {
    seq.reset(); setOpen(null); setCompare(next);
    requestAnimationFrame(()=>panel.current?.querySelector<HTMLElement>(next ? "h3" : "[aria-pressed=true]")?.focus());
  }
  return <section ref={panel} aria-label="Sample workspace">
    {compare ? <div className="comparison">
      <h3 tabIndex={-1}>Compare Live &amp; Spoof</h3><p className="sample-note">Simulated samples · Same portrait, different presentation.</p>
      <div className="compare-grid">{[samples[0],samples[2]].map((s,i)=><article key={s.id}>
        <h4>{i ? "Portrait on a phone" : "Person in front of camera"}</h4>
        <SampleFrame sample={s} result={observed(s,seq.phase)} hideLabel={seq.phase<3}/>
        <dl>{steps.slice(0,3).map((step,n)=><div key={step} className={n===1 && seq.phase>=2 ? (i?"warm":"mint"):""}><dt>{step}</dt><dd>{seq.phase>=Math.min(n+1,endStep(s)) ? readings(s)[n] : "—"}</dd></div>)}</dl>
      </article>)}</div>
      <div className="lab-actions"><button className="button button--primary" disabled={seq.busy} onClick={()=>seq.start(3)}>{seq.busy?"Comparing…":"Run comparison"}</button>
      <button className="button button--secondary" onClick={()=>switchView(false)}>Back to samples</button></div>
      <p role="status">{seq.phase===3 && "Both frames contain a face. Only the live sample reveals an identity."}</p>
    </div> : <div className="demo-body">
      <div className="input-column"><div className="sample-options" aria-label="Sample scenario">{samples.map((s,n)=><button key={s.id} ref={el=>{selectors.current[n]=el;}} aria-pressed={n===index} onClick={()=>select(n,n>=index?1:-1)} onKeyDown={e=>{
        const d=e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0;
        if(d){e.preventDefault();select(index+d,d,true);}
      }}>{s.label}</button>)}</div>
      <div className={"observation"+(open!==null?" linked":"")} onPointerDown={e=>{
        if ((e.target as Element).closest("button") || !e.isPrimary || e.button!==0) return;
        e.currentTarget.setPointerCapture(e.pointerId);startPoint.current={x:e.clientX,y:e.clientY};
      }} onPointerMove={e=>{if(startPoint.current&&!reduced()){const dx=e.clientX-startPoint.current.x;setDrag(Math.abs(dx)>Math.abs(e.clientY-startPoint.current.y)?Math.max(-36,Math.min(36,dx/3)):0);}}}
      onPointerCancel={()=>{startPoint.current=null;setDrag(0);}} onPointerUp={e=>{
        const p=startPoint.current;startPoint.current=null;setDrag(0);if(!p)return;
        const dx=e.clientX-p.x;if(Math.abs(dx)>45&&Math.abs(dx)>Math.abs(e.clientY-p.y)*1.25)select(index+(dx<0?1:-1),dx<0?1:-1);
      }}>
      <div style={{transform:"translateX("+drag+"px)"}}><div key={index} className={direction>0?"slide-next":"slide-prev"}><SampleFrame sample={sample} result={observed(sample,seq.phase)} hideLabel={seq.phase<3 || sample.result.kind==="no-face"}/></div></div>
      {done && <button className={"photo-bubble "+(index===2?"warm":"")} data-explain aria-expanded={open===(index===3?0:1)} onClick={e=>toggle(index===3?0:1,e.currentTarget)}><Info size={15}/>{index===3?"No face found":index===2?"Face on a screen":"Live face"}</button>}</div>
      {open!==null && <div className="explanation" data-explain><strong>{steps[open]}</strong><p>{sample.explanations[open]}</p><button aria-label="Close explanation" onClick={()=>{setOpen(null);trigger.current?.focus();}}>×</button></div>}
      <div className="sample-caption"><span>Simulated sample · {sample.label}</span><div><button aria-label="Previous sample" onClick={()=>select(index-1,-1)}><ArrowLeft size={17}/></button><button aria-label="Next sample" onClick={()=>select(index+1,1)}><ArrowRight size={17}/></button></div></div>
      <div className="lab-actions"><button className="button button--primary" disabled={seq.busy} onClick={()=>{setOpen(null);seq.start(endStep(sample));}}><ScanFace size={17}/>{seq.busy?"Analyzing sample…":"Run analysis"}</button>
      <button className="button button--secondary" onClick={()=>switchView(true)}>Compare Live &amp; Spoof</button></div></div>
      <section className="results" aria-label="Analysis results"><h3>Analysis results</h3><p className="results-context">{seq.busy?"Analyzing sample…":done?"Simulated results":"Ready to analyze"}</p>
      <div className="detection">{seq.phase>=1 ? values[0] : "Awaiting face detection"}{done && index===3 && <button onClick={()=>select(0,1,true)}>Choose another sample</button>}</div>
      <dl className="result-rows">{steps.slice(1).map((step,n)=>{
        const visible=seq.phase>=Math.min(n+2,endStep(sample));
        const Icon=n===0?ShieldCheck:index===2?LockKeyhole:Check;
        return <div className={"result-row"+(open===n+1 || (index===3 && open===0)?" selected-row":"")} key={step}><dt>{step}<button data-explain disabled={!done} aria-label={"Explain "+step} aria-expanded={open===n+1} onClick={e=>toggle(n+1,e.currentTarget)}><Info size={16}/></button></dt><dd><strong key={String(visible)} className={"reading "+(visible&&index===2?"warm":visible&&index<2?"mint":"")}>{visible&&<Icon size={16}/>} {visible?values[n+1]:"—"}</strong></dd></div>;
      })}</dl><p className="sr-only" role="status">{done ? values.join(". ") : ""}</p></section>
    </div>}
  </section>;
}

