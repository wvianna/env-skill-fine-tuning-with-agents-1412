import {
  CATEGORIES,
  type Category,
  type ClassificationResult,
  type HealthStatus,
  type ModelId,
  type ModelInfo,
} from '../types/classification'

const API_BASE = '/api'
const REQUEST_TIMEOUT_MS = 30000

export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS)
  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE}${path}`, { ...init, signal: controller.signal })
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiError('Tempo limite da requisição excedido (30 s).')
      }
      throw new ApiError('Não foi possível conectar à API. Verifique se o backend está em execução.')
    }
    let body: unknown = null
    try {
      body = await response.json()
    } catch {
      body = null
    }
    if (!response.ok) {
      const detail =
        body !== null &&
        typeof body === 'object' &&
        'detail' in body &&
        typeof (body as { detail: unknown }).detail === 'string'
          ? (body as { detail: string }).detail
          : `Erro HTTP ${response.status}.`
      throw new ApiError(detail, response.status)
    }
    if (body === null) {
      throw new ApiError('Resposta inválida recebida da API.')
    }
    return body as T
  } finally {
    window.clearTimeout(timer)
  }
}

function isCategory(value: unknown): value is Category {
  return typeof value === 'string' && (CATEGORIES as readonly string[]).includes(value)
}

function isModelId(value: unknown): value is ModelId {
  return value === 'fine-tuned' || value === 'base'
}

export function validateClassification(data: unknown): ClassificationResult {
  if (data === null || typeof data !== 'object') {
    throw new ApiError('Resposta inválida recebida da API.')
  }
  const candidate = data as Record<string, unknown>
  const probabilities = candidate.probabilities
  if (
    !isCategory(candidate.predicted_class) ||
    !isModelId(candidate.model) ||
    typeof candidate.confidence !== 'number' ||
    !Number.isFinite(candidate.confidence) ||
    typeof candidate.inference_time_ms !== 'number' ||
    !Number.isFinite(candidate.inference_time_ms) ||
    probabilities === null ||
    typeof probabilities !== 'object'
  ) {
    throw new ApiError('Resposta inválida recebida da API.')
  }
  const probs = probabilities as Record<string, unknown>
  for (const category of CATEGORIES) {
    const value = probs[category]
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
      throw new ApiError('Resposta inválida recebida da API.')
    }
  }
  return {
    predicted_class: candidate.predicted_class,
    confidence: candidate.confidence,
    probabilities: Object.fromEntries(
      CATEGORIES.map((category) => [category, probs[category] as number]),
    ) as Record<Category, number>,
    inference_time_ms: candidate.inference_time_ms,
    model: candidate.model,
  }
}

export async function classifyText(
  text: string,
  model: ModelId = 'fine-tuned',
): Promise<ClassificationResult> {
  const data = await request<unknown>('/classify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model }),
  })
  return validateClassification(data)
}

export function fetchHealth(): Promise<HealthStatus> {
  return request<HealthStatus>('/health')
}

export function fetchModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>('/model-info')
}

export { ApiError as ApiRequestError }
