<script setup lang="ts">
import { CheckCircle2, Clock, Gauge, Target } from 'lucide-vue-next'
import { computed } from 'vue'
import {
  CATEGORY_COLORS,
  MODEL_OPTIONS,
  type ClassificationResult,
  type PipelineState,
} from '../types/classification'

const props = defineProps<{
  result: ClassificationResult | null
  originalText: string
  pipelineState: PipelineState
}>()

const color = computed(() => (props.result ? CATEGORY_COLORS[props.result.predicted_class] : '#64748b'))
const confidencePercent = computed(() =>
  props.result ? (props.result.confidence * 100).toFixed(2) : '—',
)
const modelLabel = computed(() => {
  if (!props.result) return '—'
  return (
    MODEL_OPTIONS.find((option) => option.id === props.result?.model)?.label ??
    props.result.model
  )
})
</script>

<template>
  <section class="panel" aria-labelledby="result-title">
    <h2 id="result-title" class="panel-title">
      <Target class="h-4 w-4 text-cyan-300" aria-hidden="true" />
      Resultado da classificação
    </h2>

    <div aria-live="polite">
      <div
        v-if="result"
        class="rounded-lg border p-5 transition-colors"
        :style="{ borderColor: `${color}66`, backgroundColor: `${color}14` }"
      >
        <div class="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p class="text-xs uppercase tracking-wider text-slate-400">Categoria identificada</p>
            <p class="mt-1 text-2xl font-bold sm:text-3xl" :style="{ color }">
              {{ result.predicted_class }}
            </p>
            <p class="mt-2 text-xs text-slate-300">Modelo: {{ modelLabel }}</p>
          </div>
          <span
            class="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300"
          >
            <CheckCircle2 class="h-3.5 w-3.5" aria-hidden="true" />
            Classificação concluída
          </span>
        </div>

        <dl class="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <dt class="flex items-center gap-1.5 text-xs text-slate-400">
              <Gauge class="h-3.5 w-3.5" aria-hidden="true" />
              Probabilidade da classe vencedora
            </dt>
            <dd class="mt-1 text-lg font-semibold text-white">{{ confidencePercent }}%</dd>
          </div>
          <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <dt class="flex items-center gap-1.5 text-xs text-slate-400">
              <Clock class="h-3.5 w-3.5" aria-hidden="true" />
              Tempo de inferência (medido na API)
            </dt>
            <dd class="mt-1 text-lg font-semibold text-white">
              {{ result.inference_time_ms.toFixed(2) }} ms
            </dd>
          </div>
          <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <dt class="text-xs text-slate-400">Estado</dt>
            <dd class="mt-1 text-lg font-semibold text-emerald-300">Sucesso</dd>
          </div>
        </dl>

        <div class="mt-4 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
          <p class="text-xs text-slate-400">Descrição original submetida</p>
          <p class="mt-1 whitespace-pre-wrap text-sm text-slate-200">{{ originalText }}</p>
        </div>
      </div>

      <div
        v-else
        class="rounded-lg border border-dashed p-5 text-sm"
        :class="
          pipelineState === 'error'
            ? 'border-red-500/40 bg-red-500/5 text-red-300'
            : 'border-slate-800 bg-slate-950/40 text-slate-500'
        "
      >
        <template v-if="pipelineState === 'error'">
          Nenhum resultado disponível: a última submissão falhou.
        </template>
        <template v-else-if="pipelineState === 'processing'">
          Executando inferência real no modelo BERTimbau…
        </template>
        <template v-else>
          Submeta uma descrição de problema para visualizar a categoria identificada.
        </template>
      </div>
    </div>
  </section>
</template>
