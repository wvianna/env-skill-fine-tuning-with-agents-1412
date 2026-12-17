import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ApiError, classifyText, fetchHealth, fetchModelInfo } from '../services/api'
import type {
  ClassificationResult,
  HealthStatus,
  HistoryEntry,
  InferenceStatus,
  ModelId,
  ModelInfo,
  PipelineState,
} from '../types/classification'

const HEALTH_POLL_MS = 10000
const STEP_INTERVAL_MS = 220
// Etapas conceituais 0..5 avançam durante a espera; a etapa 6 (resultado final) só é concluída com a resposta real.
const LAST_CONCEPTUAL_STEP = 5

export function useClassification() {
  const health = ref<HealthStatus | null>(null)
  const apiAvailable = ref(false)
  const modelInfo = ref<ModelInfo | null>(null)
  const isClassifying = ref(false)
  const selectedModel = ref<ModelId>('fine-tuned')
  const result = ref<ClassificationResult | null>(null)
  const submittedText = ref('')
  const error = ref<string | null>(null)
  const history = ref<HistoryEntry[]>([])
  const pipelineState = ref<PipelineState>('idle')
  const activeStep = ref(0)
  const lastInferenceStatus = ref<InferenceStatus>('idle')

  let healthTimer: number | undefined
  let stepTimer: number | undefined
  let historyId = 0

  async function refreshHealth() {
    try {
      const status = await fetchHealth()
      health.value = status
      apiAvailable.value = true
      if (!modelInfo.value) {
        try {
          modelInfo.value = await fetchModelInfo()
        } catch {
          // model-info é complementar; health já indica disponibilidade
        }
      }
    } catch {
      health.value = null
      apiAvailable.value = false
    }
  }

  function stopStepAnimation() {
    if (stepTimer !== undefined) {
      window.clearInterval(stepTimer)
      stepTimer = undefined
    }
  }

  async function submit(text: string) {
    if (isClassifying.value) return
    const maxChars = modelInfo.value?.max_text_chars ?? 5000
    result.value = null
    error.value = null
    submittedText.value = ''
    if (!text.trim()) {
      error.value = 'Informe uma descrição do problema antes de classificar.'
      pipelineState.value = 'error'
      activeStep.value = 0
      lastInferenceStatus.value = 'error'
      return
    }
    if (text.length > maxChars) {
      error.value = `Texto muito longo (${text.length} caracteres). Limite: ${maxChars} caracteres.`
      pipelineState.value = 'error'
      activeStep.value = 0
      lastInferenceStatus.value = 'error'
      return
    }
    submittedText.value = text
    isClassifying.value = true
    pipelineState.value = 'processing'
    activeStep.value = 0
    stopStepAnimation()
    stepTimer = window.setInterval(() => {
      if (activeStep.value < LAST_CONCEPTUAL_STEP) {
        activeStep.value += 1
      }
    }, STEP_INTERVAL_MS)
    try {
      const classification = await classifyText(text, selectedModel.value)
      stopStepAnimation()
      result.value = classification
      activeStep.value = 6
      pipelineState.value = 'done'
      lastInferenceStatus.value = 'success'
      history.value = [
        {
          ...classification,
          id: ++historyId,
          timestamp: new Date(),
          text,
        },
        ...history.value,
      ]
      void refreshHealth()
    } catch (err) {
      stopStepAnimation()
      result.value = null
      error.value =
        err instanceof ApiError ? err.message : 'Erro inesperado ao classificar o problema.'
      pipelineState.value = 'error'
      lastInferenceStatus.value = 'error'
      void refreshHealth()
    } finally {
      isClassifying.value = false
    }
  }

  function clearHistory() {
    history.value = []
  }

  const totalClassifications = computed(() => history.value.length)

  const averageInferenceTime = computed(() => {
    if (history.value.length === 0) return 0
    const total = history.value.reduce((sum, item) => sum + item.inference_time_ms, 0)
    return total / history.value.length
  })

  const categoryCounts = computed(() => {
    const counts: Record<string, number> = {}
    for (const item of history.value) {
      counts[item.predicted_class] = (counts[item.predicted_class] ?? 0) + 1
    }
    return counts
  })

  onMounted(() => {
    void refreshHealth()
    healthTimer = window.setInterval(() => void refreshHealth(), HEALTH_POLL_MS)
  })

  onUnmounted(() => {
    if (healthTimer !== undefined) window.clearInterval(healthTimer)
    stopStepAnimation()
  })

  return {
    health,
    apiAvailable,
    modelInfo,
    isClassifying,
    selectedModel,
    result,
    submittedText,
    error,
    history,
    pipelineState,
    activeStep,
    lastInferenceStatus,
    totalClassifications,
    averageInferenceTime,
    categoryCounts,
    submit,
    clearHistory,
    refreshHealth,
  }
}
