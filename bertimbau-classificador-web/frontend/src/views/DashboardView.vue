<script setup lang="ts">
import { AlertTriangle, RefreshCw } from 'lucide-vue-next'
import BertimbauConcept from '../components/BertimbauConcept.vue'
import HeaderBar from '../components/HeaderBar.vue'
import HistoryTable from '../components/HistoryTable.vue'
import InputPanel from '../components/InputPanel.vue'
import MetricsPanel from '../components/MetricsPanel.vue'
import ProbabilityChart from '../components/ProbabilityChart.vue'
import ProcessingPipeline from '../components/ProcessingPipeline.vue'
import ResultPanel from '../components/ResultPanel.vue'
import { useClassification } from '../composables/useClassification'

const {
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
  averageInferenceTime,
  categoryCounts,
  submit,
  clearHistory,
  refreshHealth,
} = useClassification()
</script>

<template>
  <div class="min-h-screen">
    <HeaderBar
      :api-available="apiAvailable"
      :health="health"
      :last-inference-status="lastInferenceStatus"
    />

    <main class="mx-auto max-w-7xl space-y-5 px-4 py-6 sm:px-6">
      <div
        v-if="error"
        role="alert"
        class="flex items-start justify-between gap-3 rounded-lg border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200"
      >
        <div class="flex items-start gap-2">
          <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
          <div>
            <p class="font-semibold">Não foi possível concluir a classificação</p>
            <p class="mt-0.5 text-red-200/90">{{ error }}</p>
          </div>
        </div>
        <button
          type="button"
          class="btn-secondary !px-2.5 !py-1.5 text-xs"
          aria-label="Fechar mensagem de erro e atualizar status"
          @click="refreshHealth"
        >
          <RefreshCw class="h-3.5 w-3.5" aria-hidden="true" />
          Atualizar status
        </button>
      </div>

      <div
        v-if="health && !health.model_loaded"
        role="status"
        class="rounded-lg border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200"
      >
        O modelo não está carregado no backend. As classificações ficarão indisponíveis até a
        correção do carregamento.
      </div>

      <div class="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div class="space-y-5 lg:col-span-2">
          <InputPanel
            v-model="selectedModel"
            :disabled="isClassifying"
            :max-chars="modelInfo?.max_text_chars ?? 5000"
            @submit="submit"
          />
          <ProcessingPipeline :state="pipelineState" :active-step="activeStep" />
          <ResultPanel
            :result="result"
            :original-text="submittedText"
            :pipeline-state="pipelineState"
          />
        </div>

        <div class="space-y-5">
          <MetricsPanel
            :entries="history"
            :average-time="averageInferenceTime"
            :category-counts="categoryCounts"
            :last-inference-status="lastInferenceStatus"
          />
          <ProbabilityChart :result="result" />
        </div>
      </div>

      <BertimbauConcept />

      <HistoryTable :entries="history" @clear="clearHistory" />

      <footer class="pb-4 text-center text-xs text-slate-600">
        Inferência real executada por BERTimbau (modelo refinado com LoRA ou modelo original sem
        fine-tuning) · Apenas CPU neste ambiente quando GPU indisponível
      </footer>
    </main>
  </div>
</template>
