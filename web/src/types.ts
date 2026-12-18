export interface SampleSentence {
  tokens: string[]
  source?: string
}

export interface CorpusStats {
  sentences: number
  tokens: number
  unique: number
  vocab_ge_10: number
  clean_sentences: number
  clean_mb: number
  top_words: { word: string; count: number }[]
  corpus_name?: string
}

export interface BertStatus {
  state: 'idle' | 'loading' | 'ready' | 'error'
  ready: boolean
  model: string
  device: string
  layer_note: string
  error?: string | null
}

export interface Meta {
  project: { name: string; subtitle: string }
  corpus: CorpusStats
  samples: SampleSentence[]
  models: Record<string, any>
  lsa: {
    ready: boolean
    n_terms: number
    n_docs: number
    default_k: number
    terms_sample: string[]
    note: string
  }
  bert: BertStatus
  accel: any
}

export interface PreprocessResult {
  text: string
  sentences: { text: string; tokens: string[] }[]
  tokens: string[]
  removed: { token: string; reason: string; count: number }[]
  stats: {
    chars: number
    sentences: number
    raw_tokens: number
    kept_tokens: number
    unique: number
    removed_tokens: number
  }
  top_words: { word: string; count: number }[]
}

export interface WindowResult {
  tokens: string[]
  window: number
  center: number
  center_word: string
  lo: number
  hi: number
  items: { index: number; token: string; distance: number; role: 'center' | 'context' | 'outside' }[]
  context: { index: number; token: string; side: 'left' | 'right'; distance: number }[]
  context_count: number
  current_cbow: { context: { index: number; token: string; side: string; distance: number }[]; target: { index: number; token: string } } | null
  current_sg: { center: { index: number; token: string }; target: { index: number; token: string }; side: string; distance: number }[]
  windows: { index: number; token: string; lo: number; hi: number; left_pct: number; width_pct: number; context_indices: number[]; context_count: number }[]
  counts: { cbow: number; sg: number; ratio: number; tokens: number }
  formula: string
  conclusion: string
}

export interface LsaDoc {
  index: number
  title: string
  preview: string
  tokens: number
}

export interface LsaPayload {
  source: 'builtin' | 'custom'
  note: string
  terms: string[]
  docs: LsaDoc[]
  k: number
  k_max: number
  default_k: number
  rank: number
  n_terms: number
  n_docs: number
  total_tokens: number
  singular_values: number[]
  explained: number[]
  cumulative_explained: number[]
  explained_total: number
  reconstruction_error: number
  coords: { word: string; x: number; y: number }[]
  doc_coords: { index: number; title: string; x: number; y: number }[]
  matrix: { terms: string[]; doc_indices: number[]; doc_titles: string[]; raw: number[][]; tfidf: number[][] }
  doc_word_counts: number[]
}

export interface Neighbor {
  word: string
  score: number
  freq?: number
}

export interface PredictResult {
  model: string
  input: string | string[]
  used_context: string[]
  unknown_context: string[]
  predictions: { word: string; prob: number; score: number }[]
  note: string
}

export interface SpaceData {
  model: string
  method: string
  words: string[]
  x: number[]
  y: number[]
  freq: number[]
  note?: string
}

export interface BertAnalysis {
  sentence_a: string
  sentence_b: string
  target: string
  cosine: number
  static_cosine: number
  gap: number
  layer_cosine: { layer: number; cosine: number }[]
  layers_used: string
  model: string
  dim: number
  tokens_a: { token: string; position: number; is_target: boolean }[]
  tokens_b: { token: string; position: number; is_target: boolean }[]
  target_tokens_a: string[]
  target_tokens_b: string[]
  vector_preview_a: number[]
  vector_preview_b: number[]
  norm_a: number
  norm_b: number
  device: string
}

export interface BertPresetCase {
  word: string
  senseA: string
  senseB: string
  sentA: string
  sentB: string
  sentA2: string
  cos_amb: number
  cos_same: number
  gap: number
  baseline_with?: 'sentA' | 'sentB'
  live_amb?: BertAnalysis
  live_same?: BertAnalysis
}

export interface BertPresets {
  model: string
  layers: string
  cases: BertPresetCase[]
}
