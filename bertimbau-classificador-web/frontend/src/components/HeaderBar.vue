<script setup lang="ts">
import { Activity, Cpu, FlaskConical, ShieldAlert, ShieldCheck } from 'lucide-vue-next'
import { computed } from 'vue'
import type { HealthStatus, InferenceStatus } from '../types/classification'

const props = defineProps<{
  apiAvailable: boolean
  health: HealthStatus | null
  lastInferenceStatus: InferenceStatus
}>()

const modelLoaded = computed(() => props.health?.model_loaded === true)

const lastInferenceLabel = computed(() => {
  if (props.lastInferenceStatus === 'success') return 'Sucesso'
  if (props.lastInferenceStatus === 'error') return 'Erro'
  return 'Aguardando'
})

const lastInferenceOk = computed(() => props.lastInferenceStatus === 'success')
</script>

<template>
  <header class="border-b border-slate-800 bg-slate-950/80 backdrop-blur">
    <div class="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
      <div class="flex items-start gap-3">
        <div class="mt-0.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-2 text-cyan-300">
          <FlaskConical class="h-6 w-6" aria-hidden="true" />
        </div>
        <div>
          <h1 class="text-xl font-semibold tracking-tight text-white sm:text-2xl">
            Laboratório de Classificação Inteligente
          </h1>
          <p class="mt-1 text-sm text-slate-400">
            Classificação automática de problemas técnicos utilizando BERTimbau.
          </p>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-2" aria-live="polite">
        <span
          class="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium"
          :class="
            apiAvailable
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
              : 'border-red-500/30 bg-red-500/10 text-red-300'
          "
        >
          <Activity class="h-3.5 w-3.5" aria-hidden="true" />
          {{ apiAvailable ? 'API disponível' : 'API indisponível' }}
        </span>
        <span
          class="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium"
          :class="
            modelLoaded
              ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
              : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
          "
        >
          <Cpu class="h-3.5 w-3.5" aria-hidden="true" />
          {{ modelLoaded ? 'Modelo carregado' : 'Modelo não carregado' }}
        </span>
        <span
          class="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium"
          :class="
            lastInferenceStatus === 'error'
              ? 'border-red-500/30 bg-red-500/10 text-red-300'
              : lastInferenceOk
                ? 'border-violet-500/30 bg-violet-500/10 text-violet-300'
                : 'border-slate-700 bg-slate-900 text-slate-400'
          "
        >
          <component
            :is="lastInferenceStatus === 'error' ? ShieldAlert : ShieldCheck"
            class="h-3.5 w-3.5"
            aria-hidden="true"
          />
          Última inferência: {{ lastInferenceLabel }}
        </span>
      </div>
    </div>
  </header>
</template>
