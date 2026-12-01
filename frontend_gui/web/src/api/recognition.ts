import type { AnalysisResult } from "../analysis";
import type { ApiScore, VerifyResponse } from "./types";
import { postImage } from "./client";

function probability(value: unknown): ApiScore | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? { value, unit: "probability" }
    : undefined;
}

function cosine(value: unknown): ApiScore | undefined {
  return typeof value === "number" && Number.isFinite(value)
    ? { value, unit: "cosine" }
    : undefined;
}

export function mapVerifyResponse(payload: VerifyResponse): AnalysisResult {
  const analysis = payload.analysis;
  if (!analysis || analysis.kind === "no-face") {
    return { kind: "no-face", origin: "model" };
  }

  const similarity = analysis.identity?.similarity ?? cosine(payload.details?.match_score);
  const identity = analysis.identity?.status === "matched"
    ? {
        status: "matched" as const,
        name: analysis.identity.name || payload.details?.name || "Unknown",
        ...(similarity ? { similarity } : {}),
      }
    : {
        status: "unknown" as const,
        ...(similarity ? { similarity } : {}),
      };

  const liveConfidence = analysis.liveness?.confidence ?? probability(payload.details?.liveness_score);
  const expressionConfidence = analysis.expression?.confidence ?? probability(payload.details?.emotion?.confidence);

  return {
    kind: "face",
    origin: "model",
    face: analysis.face,
    ...(analysis.liveness
      ? { liveness: { status: analysis.liveness.status, ...(liveConfidence ? { confidence: liveConfidence } : {}) } }
      : {}),
    identity,
    ...(analysis.expression
      ? { expression: { label: analysis.expression.label, ...(expressionConfidence ? { confidence: expressionConfidence } : {}) } }
      : {}),
  };
}

export async function verifyImage(image: File | Blob, signal?: AbortSignal): Promise<AnalysisResult> {
  const response = await postImage<VerifyResponse>("/api/verify", image, signal);
  return mapVerifyResponse(response);
}

export async function verifySampleImage(imagePath: string, signal?: AbortSignal): Promise<AnalysisResult> {
  const imageResponse = await fetch(imagePath, { signal });
  if (!imageResponse.ok) throw new Error(`Could not load sample image (${imageResponse.status}).`);
  const image = await imageResponse.blob();
  return verifyImage(image, signal);
}
