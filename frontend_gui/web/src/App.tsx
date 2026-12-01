import { ArrowDown, ArrowDownRight, ArrowUpRight, Moon, Sun, ScanFace } from "lucide-react";
import { useState } from "react";
import { readings, steps } from "./SampleLab";
import { samples } from "./analysis";
import { Demo } from "./Demo";
import { SampleFrame } from "./SampleFrame";

const repo = "https://github.com/hieugia090806/Facial_Recognition_with_Emotion_and_Liveliness";

function Brand() {
  return (
    <>
      <ScanFace size={24} strokeWidth={1.65} aria-hidden="true" />
      <span>Face Recognition Lab</span>
    </>
  );
}

function ThemeToggle() {
  const [light, setLight] = useState(() => document.documentElement.dataset.theme === "light");
  function toggle() {
    const theme = light ? "dark" : "light";
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", light ? "#0c0e12" : "#f5f8f6");
    setLight(!light);
    try { localStorage.setItem("face-lab-theme", theme); } catch { /* The switch still works for this visit. */ }
  }
  const Icon = light ? Moon : Sun;
  const label = light ? "Switch to dark mode" : "Switch to light mode";
  return <button className="theme-toggle" type="button" onClick={toggle} aria-label={label} title={label}><Icon size={19} aria-hidden="true" /></button>;
}

function Header() {
  return (
    <header className="site-header">
      <div className="shell nav-row">
        <a href="#top" className="wordmark"><Brand /></a>
        <nav aria-label="Main navigation">
          <a className="nav-link" href="#how-it-works">How it works</a>
          <a className="nav-link" href={repo}>GitHub <ArrowUpRight aria-hidden="true" size={14} /></a>
          <ThemeToggle />
          <a className="button button--secondary nav-cta" onClick={()=>window.dispatchEvent(new Event("enter-demo"))} href="#demo">Try the demo <ArrowDownRight aria-hidden="true" size={15} /></a>
        </nav>
      </div>
    </header>
  );
}

function Hero() {
  const sample = samples[0];
  return (
    <section className="hero shell" aria-labelledby="hero-heading">
      <div className="hero-copy">
        <h1 id="hero-heading">Face Recognition <span>Lab</span></h1>
        <p className="hero-description">See how a liveness check changes what a face recognition system can reveal.</p>
        <div className="hero-actions">
          <a className="button button--primary hero-cta" onClick={()=>window.dispatchEvent(new Event("enter-demo"))} href="#demo">Try the demo <ArrowDown size={17} aria-hidden="true" /></a>
          <a className="button button--text" href="#how-it-works">See how it works <ArrowDownRight size={16} aria-hidden="true" /></a>
        </div>
      </div>
      <figure className="hero-figure">
        <SampleFrame sample={sample} result={sample.result} illustrative />
        <figcaption><span><i aria-hidden="true" />Sample preview</span><span>Face detected · Live</span></figcaption>
      </figure>
    </section>
  );
}

function Pipeline() {
  const [step,setStep]=useState(0);
  const sample=samples[0];
  return <section className="pipeline shell" id="how-it-works">
    <div className="section-intro"><h2>How it works</h2><p>Select a step to inspect the same simulated portrait.</p></div>
    <div className="guide-grid"><div className="guide-frame" data-step={step}><SampleFrame sample={sample} result={sample.result} hideLabel={step!==2}/>
    <span className="guide-bubble">{readings(sample.result)[step]}</span></div><div className="guide-steps">{steps.map((title,i)=><button key={title} aria-pressed={i===step} onClick={()=>setStep(i)}><strong>{title}</strong>{i===step&&<span>{sample.explanations[i]}</span>}</button>)}</div></div>
    <p className="academic-note">Samples use fixed results. Connecting an inference model is the next step for webcam and upload analysis.</p>
  </section>;
}

function Footer() {
  return (
    <footer className="site-footer">
      <div className="shell footer-row">
        <div>
          <p className="footer-name">Facial Recognition with Emotion and Liveliness</p>
          <p>COS30082 Applied Machine Learning · Swinburne University of Technology</p>
        </div>
        <a href={repo}>GitHub <ArrowUpRight size={15} aria-hidden="true" /></a>
      </div>
    </footer>
  );
}

export default function App() {
  return (
    <>
      <a href="#main-content" className="skip-link">Skip to content</a>
      <div id="top" />
      <Header />
      <main id="main-content" tabIndex={-1}>
        <Hero />
        <Demo />
        <Pipeline />
      </main>
      <Footer />
    </>
  );
}
