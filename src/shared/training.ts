/**
 * Train — datasets, fine-tuning and "become the best at …" RL jobs (SPEC-PHASE3.md §5.1). Shared by server and web
 * UI; re-exported from protocol.ts.
 */

export interface TrainingEnvStatus {
  checkedAt: number;
  /** interpreter used to create the venv */
  python: { found: boolean; version: string | null; path: string | null };
  venv: { exists: boolean; path: string; pythonVersion: string | null };
  /** torch, transformers, peft, trl, datasets, accelerate, safetensors, huggingface_hub, gguf, unsloth → version or null */
  packages: Record<string, string | null>;
  /** what torch actually uses */
  device: 'rocm' | 'cuda' | 'cpu' | null;
  gpuName: string | null;
  gpuMemoryGb: number | null;
  /** llama.cpp convert_hf_to_gguf.py */
  converter: { available: boolean; path: string | null };
  diskFreeGb: number | null;
  setupRunning: boolean;
  /** can run LoRA/RL jobs */
  ready: boolean;
  issues: string[];
}

export type DatasetKind = 'chat' | 'preference';

export type DatasetSource =
  | { kind: 'folder'; path: string; include: string; teacherModel: string; pairsPerChunk: number }
  | { kind: 'sessions'; sessionIds: string[] }
  /** Claude Code transcripts from ~/.claude/projects (SPEC-PHASE3 §23.4 teacher traces); `projects` empty = all */
  | { kind: 'claude'; projects: string[]; includeThinking: boolean; sinceDays: number | null; maxExamples: number }
  | {
      kind: 'huggingface';
      repo: string;
      config: string | null;
      split: string;
      maxRows: number;
      mapping: Record<string, string> | null;
    }
  | { kind: 'synthetic'; topic: string; teacherModel: string; count: number }
  | { kind: 'urls'; urls: string[]; teacherModel: string; pairsPerChunk: number }
  | { kind: 'upload'; filename: string }
  | { kind: 'manual' }
  /** examples produced by a data collector (SPEC-PHASE3.md §10.2) */
  | { kind: 'collector'; collectorId: string };

/** One project folder under ~/.claude/projects (GET /api/training/claude/projects). */
export interface ClaudeProjectInfo {
  /** folder name (the id used in a `claude` source) */
  id: string;
  /** working directory recorded in the transcripts, null when unknown */
  cwd: string | null;
  sessions: number;
  bytes: number;
  lastModified: number;
}

export interface DatasetInfo {
  id: string;
  name: string;
  description: string;
  kind: DatasetKind;
  createdAt: number;
  updatedAt: number;
  examples: number;
  tokensEstimate: number;
  sources: DatasetSource[];
  building: boolean;
  buildProgress: number | null;
  buildDetail: string | null;
  error: string | null;
}

export type ChatExample = { messages: { role: 'system' | 'user' | 'assistant'; content: string }[] };

export type PreferenceExample = { prompt: string; chosen: string; rejected: string };

export type TrainingMethod = 'modelfile' | 'lora' | 'rl';

export interface TrainingHyper {
  epochs: number;
  learningRate: number;
  loraRank: number;
  loraAlpha: number;
  batchSize: number;
  gradAccum: number;
  maxSeqLen: number;
}

export interface RLConfig {
  /** "become the best at …" */
  objective: string;
  /** strong Ollama model: data generation + reference answers */
  teacherModel: string;
  /** scores samples (reward) and evals */
  judgeModel: string;
  sources: { huggingface: boolean; synthetic: boolean; urls: string[]; folder: string | null };
  /** default 4 */
  rounds: number;
  /** default 150 */
  promptsPerRound: number;
  /** best-of-N, default 4 */
  samplesPerPrompt: number;
  /** held-out eval prompts, default 40 */
  evalSize: number;
  /** default 90 */
  targetScore: number;
  /** default 'rft+dpo' */
  algorithm: 'rft' | 'dpo' | 'rft+dpo';
}

export interface TrainingJobConfig {
  /** output Ollama model name, e.g. "sql-expert" */
  name: string;
  method: TrainingMethod;
  /** modelfile: Ollama model; lora/rl: Hugging Face repo id */
  baseModel: string;
  datasetIds: string[];
  evalDatasetId: string | null;
  device: 'auto' | 'gpu' | 'cpu';
  hyper: TrainingHyper;
  quantize: 'q4_K_M' | 'q8_0' | 'f16';
  systemPrompt: string;
  rl: RLConfig | null;
}

export type TrainingPhase =
  | 'queued'
  | 'preparing'
  | 'collecting_data'
  | 'building_eval'
  | 'baseline_eval'
  | 'generating'
  | 'judging'
  | 'training'
  | 'exporting'
  | 'importing'
  | 'evaluating'
  | 'done'
  | 'failed'
  | 'stopped';

export interface TrainingMetricPoint {
  step: number;
  epoch: number;
  loss: number | null;
  evalLoss: number | null;
  learningRate: number | null;
  time: number;
}

export interface TrainingRound {
  index: number;
  startedAt: number;
  endedAt: number | null;
  prompts: number;
  samples: number;
  keptExamples: number;
  preferencePairs: number;
  /** mean judge score of student samples (0-100) */
  meanReward: number | null;
  /** held-out eval after this round (0-100) */
  evalScore: number | null;
  /** improved over best → kept */
  accepted: boolean | null;
  /** Ollama model for this round */
  model: string | null;
  notes: string;
}

export interface TrainingSample {
  prompt: string;
  samples: { text: string; reward: number }[];
  chosen: string | null;
  round: number;
}

export interface TrainingJob {
  id: string;
  createdAt: number;
  updatedAt: number;
  config: TrainingJobConfig;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'stopped';
  phase: TrainingPhase;
  phaseDetail: string | null;
  progress: number | null;
  /** ≤ 2000 points (downsample) */
  metrics: TrainingMetricPoint[];
  rounds: TrainingRound[];
  /** baseline, teacher reference, rounds, final */
  evals: { label: string; model: string; score: number; at: number }[];
  outputModel: string | null;
  artifactsDir: string;
  /** last ~300 lines */
  logTail: string;
  error: string | null;
  /**
   * Set by the server on stopped/failed LoRA jobs that can continue (POST /training/jobs/:id/resume): where the run
   * picks up again. null/absent = nothing saved to continue from.
   */
  resumable?: TrainingResumePoint | null;
}

/** Where a resumed LoRA job continues: inside SFT or DPO training (from checkpoint `step`), or after training (export). */
export interface TrainingResumePoint {
  stage: 'sft' | 'dpo' | 'export';
  /** checkpoint step inside that training stage; null when the stage starts over (or for export) */
  step: number | null;
}

export interface CompareResult {
  prompt: string;
  outputs: { model: string; text: string; score: number | null }[];
}

// ───────── REST bodies & responses (prefix /api/training) ─────────

/** POST /env/setup → TrainingEnvStatus (setup streams `training_log` with jobId 'env') */
export interface SetupTrainingEnvRequest {
  device: 'auto' | 'gpu' | 'cpu';
}

/** POST /datasets → DatasetInfo */
export interface CreateDatasetRequest {
  name: string;
  description?: string;
  kind: DatasetKind;
}

/** POST /datasets/:id/sources → DatasetInfo (starts a build; progress via `dataset_updated`) */
export interface AddDatasetSourceRequest {
  source: DatasetSource;
}

/** POST /datasets/:id/examples → DatasetInfo */
export interface AddDatasetExamplesRequest {
  examples: (ChatExample | PreferenceExample)[];
}

/** GET /datasets/:id/examples?offset&limit */
export interface DatasetExamplesPage {
  offset: number;
  limit: number;
  total: number;
  examples: (ChatExample | PreferenceExample)[];
}

/** POST /jobs → TrainingJob */
export interface CreateTrainingJobRequest {
  config: TrainingJobConfig;
}

/** POST /compare → CompareResult[] */
export interface CompareRequest {
  models: string[];
  prompts?: string[];
  evalDatasetId?: string | null;
  judgeModel?: string | null;
}

/** GET /hf/datasets?q= → HfDatasetHit[] */
export interface HfDatasetHit {
  id: string;
  downloads: number;
  likes: number;
  /** description snippet ('' when none) */
  description: string;
  gated: boolean;
}

/** GET /hf/datasets/:repo/info (via datasets-server) */
export interface HfDatasetInfo {
  repo: string;
  configs: string[];
  splits: { config: string; split: string; numRows: number | null }[];
  /** columns of the first config/split */
  columns: string[];
  /** first rows (≤ 5) of the first config/split */
  preview: Record<string, unknown>[];
  /** auto-detected schema name (e.g. 'messages', 'conversations', 'instruction', 'prompt_response', 'question_answer', 'preference'); null → a mapping is required */
  detectedSchema: string | null;
}

/** GET /hf/models?q= → HfModelHit[] (text-generation, sorted by downloads) */
export interface HfModelHit {
  id: string;
  downloads: number;
  likes: number;
  /** gated models need a Hugging Face token */
  gated: boolean;
  /** parameter count in billions when known */
  paramsB: number | null;
  /** e.g. "1.5B", "7B" */
  sizeHint: string | null;
}

// ───────── base models (SPEC-PHASE3.md §9.2) ─────────

/** A Hugging Face base model that can be fine-tuned locally. */
export interface BaseModelOption {
  /** Hugging Face repo id, e.g. "Qwen/Qwen3-1.7B" */
  id: string;
  /** e.g. "Qwen3 1.7B" */
  label: string;
  /** e.g. "qwen3", "llama", "gemma", "smollm", "phi" */
  family: string;
  paramsB: number;
  contextLength: number | null;
  /** estimated VRAM for bf16 LoRA (seq 2048, batch 1, gradient checkpointing) */
  loraVramGb: number;
  /** compared with the detected GPU memory; null when unknown */
  fitsGpu: boolean | null;
  /** gated repos need a Hugging Face token (Settings) */
  gated: boolean;
  license: string;
  /** installed Ollama model this corresponds to, e.g. "gemma3:4b" */
  installedOllamaMatch: string | null;
  recommended: boolean;
  /** weights already in the local HF cache */
  downloaded: boolean;
  /** e.g. download size, strengths, "needs a HF token" */
  notes: string;
}

/** GET /api/training/base-models → BaseModelCatalog */
export interface BaseModelCatalog {
  gpuMemoryGb: number | null;
  /** what "Recommend for me" picks (largest recommended option that fits with headroom) */
  recommendedId: string | null;
  options: BaseModelOption[];
  /** installed Ollama models that can't be fine-tuned locally, with the reason and a trainable alternative */
  notTrainable: { ollamaModel: string; reason: string; suggestedId: string | null }[];
  /** best installed models to use as teacher / judge (largest capable first) */
  suggestedTeachers: string[];
}
