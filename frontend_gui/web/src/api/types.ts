export type ApiScore = {
  value: number;
  unit: "probability" | "cosine";
};

export type VerifyAnalysis =
  | {
      kind: "no-face";
      origin: "model";
    }
  | {
      kind: "face";
      origin: "model";
      face: {
        bounds: { x: number; y: number; width: number; height: number };
        near_frame_edge?: boolean;
        landmarks?: readonly { x: number; y: number }[];
      };
      liveness?: {
        status: "live" | "spoof" | "inconclusive";
        confidence?: ApiScore;
      };
      identity?:
        | { status: "matched"; name: string; similarity?: ApiScore }
        | { status: "unknown"; similarity?: ApiScore };
      expression?: { label: string; confidence?: ApiScore };
    };

export type VerifyResponse = {
  status: "VERIFIED" | "NOT FOUND" | "SPOOF" | "NO FACE" | string;
  analysis: VerifyAnalysis;
  details?: {
    name?: string | null;
    match_score?: number | null;
    match_threshold?: number;
    liveness_score?: number | null;
    liveness_threshold?: number;
    emotion?: {
      label?: string;
      confidence?: number;
    };
  };
  timings_ms?: Record<string, number>;
  image_size?: { width: number; height: number };
};
