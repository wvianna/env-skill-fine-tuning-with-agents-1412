export const CATEGORIES = ['HARDWARE', 'SOFTWARE', 'REDE', 'INFRAESTRUTURA'] as const

export type Category = (typeof CATEGORIES)[number]

export const CATEGORY_COLORS: Record<Category, string> = {
  HARDWARE: '#3b82f6',
  SOFTWARE: '#8b5cf6',
  REDE: '#22c55e',
  INFRAESTRUTURA: '#f97316',
}

export type ModelId = 'fine-tuned' | 'base'

export const MODEL_OPTIONS: { id: ModelId; label: string; shortLabel: string }[] = [
  {
    id: 'fine-tuned',
    label: 'Modelo refinado (BERTimbau + LoRA)',
    shortLabel: 'Refinado',
  },
  {
    id: 'base',
    label: 'Modelo original (BERTimbau sem fine-tuning)',
    shortLabel: 'Original',
  },
]

export const EXAMPLES: { label: string; text: string }[] = [
  {
    label: 'Exemplo 1 — Hardware',
    text: 'O computador não liga e não apresenta nenhum sinal de funcionamento.',
  },
  {
    label: 'Exemplo 2 — Software',
    text: 'O sistema operacional apresenta erro ao iniciar um determinado aplicativo.',
  },
  {
    label: 'Exemplo 3 — Rede',
    text: 'Não consigo acessar a internet, embora o computador esteja ligado.',
  },
  {
    label: 'Exemplo 4 — Infraestrutura',
    text: 'O servidor está desligando inesperadamente devido a problemas na alimentação elétrica.',
  },
]

export interface ClassificationResult {
  predicted_class: Category
  confidence: number
  probabilities: Record<Category, number>
  inference_time_ms: number
  model: ModelId
}

export interface HealthStatus {
  status: string
  model_loaded: boolean
  device: string
  models_loaded: Record<ModelId, boolean>
}

export interface ModelInfo {
  model_name: string
  architecture: string
  num_classes: number
  classes: Category[]
  model_loaded: boolean
  device: string
  max_length: number
  max_text_chars: number
  models: { id: ModelId; label: string; loaded: boolean }[]
}

export interface HistoryEntry extends ClassificationResult {
  id: number
  timestamp: Date
  text: string
}

export type PipelineState = 'idle' | 'processing' | 'done' | 'error'
export type InferenceStatus = 'idle' | 'success' | 'error'
