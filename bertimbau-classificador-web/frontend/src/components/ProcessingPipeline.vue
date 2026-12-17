<script setup lang="ts">
import {
  BarChart3,
  CheckCircle2,
  Circle,
  FileText,
  Layers,
  Loader2,
  Network,
  Scissors,
  Target,
  XCircle,
} from 'lucide-vue-next'
import { computed } from 'vue'
import type { PipelineState } from '../types/classification'

const props = defineProps<{
  state: PipelineState
  activeStep: number
}>()

const steps = [
  { label: 'Texto de entrada', description: 'Descrição recebida da interface', icon: FileText },
  { label: 'Tokenização', description: 'Segmentação em tokens do BERTimbau', icon: Scissors },
  { label: 'Embeddings', description: 'Representação vetorial dos tokens', icon: Layers },
  { label: 'BERTimbau', description: 'Transformer contextual (12 camadas)', icon: Network },
  { label: 'Camada de classificação', description: 'Logits para as 4 categorias', icon: Target },
  { label: 'Probabilidades', description: 'Softmax normalizado da saída', icon: BarChart3 },
  { label: 'Resultado final', description: 'Classe prevista e confiança', icon: CheckCircle2 },
]

type StepStatus = 'pending' | 'processing' | 'done' | 'error'

function statusFor(index: number): StepStatus {
  if (props.state === 'idle') return 'pending'
  if (props.state === 'done') return 'done'
  if (props.state === 'error') {
    if (index < props.activeStep) return 'done'
    if (index === props.activeStep) return 'error'
    return 'pending'
  }
  if (index < props.activeStep) return 'done'
  if (index === props.activeStep) return 'processing'
  return 'pending'
}

const overallLabel = computed(() => {
  if (props.state === 'processing') return 'Processando inferência'
  if (props.state === 'done') return 'Processo concluído'
  if (props.state === 'error') return 'Erro no processamento'
  return 'Aguardando submissão'
})
</script>

<template>
  <section class="panel" aria-labelledby="pipeline-title">
    <div class="mb-1 flex items-center justify-between gap-2">
      <h2 id="pipeline-title" class="panel-title !mb-0">
        Pipeline de processamento
      </h2>
      <span class="text-xs text-slate-400" aria-live="polite">{{ overallLabel }}</span>
    </div>
    <p class="mb-4 text-xs text-slate-500">
      Representação conceitual do fluxo de classificação — etapas ilustrativas, sem instrumentação
      interna do modelo. A única medição real exibida é o tempo de inferência retornado pela API.
    </p>

    <ol class="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
      <li
        v-for="(step, index) in steps"
        :key="step.label"
        class="flex items-start gap-3 rounded-lg border p-3 transition-colors duration-300"
        :class="{
          'border-slate-800 bg-slate-950/50': statusFor(index) === 'pending',
          'step-processing border-cyan-400/60 bg-cyan-500/10': statusFor(index) === 'processing',
          'border-emerald-500/40 bg-emerald-500/5': statusFor(index) === 'done',
          'border-red-500/50 bg-red-500/10': statusFor(index) === 'error',
        }"
        :aria-current="statusFor(index) === 'processing' ? 'step' : undefined"
      >
        <span class="mt-0.5 shrink-0" aria-hidden="true">
          <Loader2 v-if="statusFor(index) === 'processing'" class="h-4 w-4 animate-spin text-cyan-300" />
          <XCircle v-else-if="statusFor(index) === 'error'" class="h-4 w-4 text-red-400" />
          <CheckCircle2 v-else-if="statusFor(index) === 'done'" class="h-4 w-4 text-emerald-400" />
          <Circle v-else class="h-4 w-4 text-slate-600" />
        </span>
        <div class="min-w-0">
          <div class="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <span class="text-slate-500">{{ index + 1 }}.</span>
            <component :is="step.icon" class="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
            <span class="truncate">{{ step.label }}</span>
          </div>
          <p class="mt-0.5 text-[11px] text-slate-500">{{ step.description }}</p>
          <p class="mt-1 text-[11px] font-medium" :class="{
            'text-slate-600': statusFor(index) === 'pending',
            'text-cyan-300': statusFor(index) === 'processing',
            'text-emerald-400': statusFor(index) === 'done',
            'text-red-400': statusFor(index) === 'error',
          }">
            {{
              statusFor(index) === 'pending'
                ? 'Aguardando'
                : statusFor(index) === 'processing'
                  ? 'Processando'
                  : statusFor(index) === 'done'
                    ? 'Concluído'
                    : 'Erro'
            }}
          </p>
        </div>
      </li>
    </ol>
  </section>
</template>
