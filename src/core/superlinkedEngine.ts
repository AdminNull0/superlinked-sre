import type { IncidentSeverity, LiveIncident } from './githubFeed';

export interface MultiSpaceWeights {
  textWeight: number;
  recencyWeight: number;
  severityWeight: number;
}

export interface NormalizedWeights {
  text: number;
  recency: number;
  severity: number;
}

export interface VectorDiagnostics {
  dimensions: number;
  l2Norm: number;
  nonZeroBins: number;
  matchedTerms: string[];
  rawSpaces: {
    textSim: number;
    recencySim: number;
    severitySim: number;
  };
  normalizedWeights: NormalizedWeights;
  embeddingPreview: number[];
}

export interface RankedIncident {
  incident: LiveIncident;
  textContrib: number;
  recencyContrib: number;
  severityContrib: number;
  compositeScore: number;
  diagnostics: VectorDiagnostics;
}

export interface MultiSpaceSearchResponse {
  query: string;
  repo: string;
  weights: NormalizedWeights;
  totalEvaluated: number;
  ranked: RankedIncident[];
}

export const TEXT_VECTOR_DIM = 256;
export const RECENCY_HALF_LIFE_HOURS = 168; // 7 days

const STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'that',
  'this',
  'from',
  'into',
  'when',
  'after',
  'before',
  'issue',
  'error',
  'using',
  'cannot',
  'fails',
  'failed',
  'does',
  'not',
]);

function fnv1aHash(str: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

export function tokenizeEngineeringText(input: string): string[] {
  const cleaned = input
    .toLowerCase()
    .replace(/[^a-z0-9_./:-]+/g, ' ')
    .trim();
  if (!cleaned) return [];
  const rawTokens = cleaned.split(/\s+/);
  const tokens: string[] = [];
  for (const tok of rawTokens) {
    if (tok.length < 2 || STOPWORDS.has(tok)) continue;
    tokens.push(tok);
    // Split camelCase / snake_case / path parts for sub-symbol recall
    const subParts = tok.split(/[/_.:-]+/).filter((p) => p.length >= 2 && !STOPWORDS.has(p));
    for (const part of subParts) {
      if (part !== tok) tokens.push(part);
    }
  }
  return tokens;
}

/**
 * Projects text into a 256-dimensional L2-normalized sparse embedding
 * combining weighted word tokens and character trigrams (Superlinked TextSimilaritySpace model).
 */
export function embedTextSpace(
  weightedSegments: Array<{ text: string; boost: number }>,
): { vector: Float64Array; tokens: Set<string>; nonZeroBins: number } {
  const vec = new Float64Array(TEXT_VECTOR_DIM);
  const tokenSet = new Set<string>();

  for (const seg of weightedSegments) {
    if (!seg.text) continue;
    const tokens = tokenizeEngineeringText(seg.text);
    const seenInSeg = new Map<string, number>();
    for (const tok of tokens) {
      tokenSet.add(tok);
      seenInSeg.set(tok, (seenInSeg.get(tok) ?? 0) + 1);
    }

    for (const [tok, tf] of seenInSeg.entries()) {
      const tfWeight = (1 + Math.log(tf)) * seg.boost;
      const bin = fnv1aHash(`tok:${tok}`) % TEXT_VECTOR_DIM;
      vec[bin] = (vec[bin] ?? 0) + tfWeight;

      // Character trigrams provide fuzzy recall on stack traces & symbol mutations
      if (tok.length >= 4) {
        const padded = `_${tok}_`;
        for (let i = 0; i <= padded.length - 3; i += 1) {
          const tri = padded.slice(i, i + 3);
          const triBin = fnv1aHash(`tri:${tri}`) % TEXT_VECTOR_DIM;
          vec[triBin] = (vec[triBin] ?? 0) + tfWeight * 0.22;
        }
      }
    }
  }

  let normSq = 0;
  let nonZeroBins = 0;
  for (let i = 0; i < TEXT_VECTOR_DIM; i += 1) {
    const val = vec[i] ?? 0;
    if (val !== 0) {
      normSq += val * val;
      nonZeroBins += 1;
    }
  }

  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (let i = 0; i < TEXT_VECTOR_DIM; i += 1) {
      vec[i] = (vec[i] ?? 0) / norm;
    }
  }

  return { vector: vec, tokens: tokenSet, nonZeroBins };
}

export function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  for (let i = 0; i < len; i += 1) {
    dot += (a[i] ?? 0) * (b[i] ?? 0);
  }
  return Math.max(0, Math.min(1, dot));
}

/**
 * Superlinked RecencySpace: exponential decay with 168h (7-day) half-life.
 */
export function computeRecencySpaceScore(ageHours: number): number {
  const safeAge = Math.max(0, Number.isFinite(ageHours) ? ageHours : 0);
  const decay = Math.exp((-Math.LN2 * safeAge) / RECENCY_HALF_LIFE_HOURS);
  return Math.max(0, Math.min(1, decay));
}

const SEVERITY_BASE: Record<IncidentSeverity, number> = {
  CRITICAL: 0.72,
  HIGH: 0.54,
  MEDIUM: 0.34,
  LOW: 0.16,
};

/**
 * Superlinked NumberSpace: combines deterministic severity tier with log-normalized
 * comment velocity & community reaction signal into [0, 1].
 */
export function computeSeveritySpaceScore(
  severity: IncidentSeverity,
  comments: number,
  reactionsCount: number,
): number {
  const base = SEVERITY_BASE[severity] ?? 0.25;
  const engagement = Math.max(0, comments) + Math.max(0, reactionsCount) * 1.5;
  const engagementBonus = 0.28 * Math.min(1, Math.log1p(engagement) / Math.log1p(45));
  return Math.max(0, Math.min(1, base + engagementBonus));
}

export function normalizeSpaceWeights(weights: MultiSpaceWeights): NormalizedWeights {
  const t = Math.max(0, Number.isFinite(weights.textWeight) ? weights.textWeight : 0);
  const r = Math.max(0, Number.isFinite(weights.recencyWeight) ? weights.recencyWeight : 0);
  const s = Math.max(0, Number.isFinite(weights.severityWeight) ? weights.severityWeight : 0);
  const sum = t + r + s;
  if (sum <= 0) {
    return { text: 1, recency: 0, severity: 0 };
  }
  return {
    text: Number((t / sum).toFixed(4)),
    recency: Number((r / sum).toFixed(4)),
    severity: Number((s / sum).toFixed(4)),
  };
}

export function rankIncidentsMultiSpace(
  incidents: LiveIncident[],
  query: string,
  weights: MultiSpaceWeights,
  limit = 30,
): MultiSpaceSearchResponse {
  const normalizedWeights = normalizeSpaceWeights(weights);
  const cleanQuery = query.trim();
  const queryEmbedded = embedTextSpace([{ text: cleanQuery, boost: 1.0 }]);

  const ranked: RankedIncident[] = incidents.map((inc) => {
    const docEmbedded = embedTextSpace([
      { text: inc.title, boost: 2.1 },
      { text: inc.labels.join(' '), boost: 1.55 },
      { text: inc.bodySnippet, boost: 0.9 },
    ]);

    const rawTextSim = cleanQuery.length > 0 ? cosineSimilarity(queryEmbedded.vector, docEmbedded.vector) : 0.45;
    const rawRecencySim = computeRecencySpaceScore(inc.ageHours);
    const rawSeveritySim = computeSeveritySpaceScore(inc.severity, inc.comments, inc.reactionsCount);

    const matchedTerms: string[] = [];
    for (const qTok of queryEmbedded.tokens) {
      if (docEmbedded.tokens.has(qTok)) {
        matchedTerms.push(qTok);
      }
    }

    const textContrib = Number((normalizedWeights.text * rawTextSim * 100).toFixed(2));
    const recencyContrib = Number((normalizedWeights.recency * rawRecencySim * 100).toFixed(2));
    const severityContrib = Number((normalizedWeights.severity * rawSeveritySim * 100).toFixed(2));
    const compositeScore = Number((textContrib + recencyContrib + severityContrib).toFixed(2));

    let l2Check = 0;
    for (let i = 0; i < docEmbedded.vector.length; i += 1) {
      const v = docEmbedded.vector[i] ?? 0;
      l2Check += v * v;
    }

    const preview: number[] = [];
    for (let i = 0; i < 8; i += 1) {
      preview.push(Number((docEmbedded.vector[i] ?? 0).toFixed(4)));
    }

    return {
      incident: inc,
      textContrib,
      recencyContrib,
      severityContrib,
      compositeScore,
      diagnostics: {
        dimensions: TEXT_VECTOR_DIM,
        l2Norm: Number(Math.sqrt(l2Check).toFixed(4)),
        nonZeroBins: docEmbedded.nonZeroBins,
        matchedTerms: matchedTerms.slice(0, 8),
        rawSpaces: {
          textSim: Number(rawTextSim.toFixed(4)),
          recencySim: Number(rawRecencySim.toFixed(4)),
          severitySim: Number(rawSeveritySim.toFixed(4)),
        },
        normalizedWeights,
        embeddingPreview: preview,
      },
    };
  });

  ranked.sort((a, b) => b.compositeScore - a.compositeScore || a.incident.number - b.incident.number);

  return {
    query: cleanQuery,
    repo: incidents[0]?.repo ?? 'unknown',
    weights: normalizedWeights,
    totalEvaluated: incidents.length,
    ranked: ranked.slice(0, Math.max(1, Math.min(35, limit))),
  };
}
