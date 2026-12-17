<script setup lang="ts">
import { Activity, BarChart2, Clock, ListChecks } from 'lucide-vue-next'
import { computed } from 'vue'
import {
  CATEGORIES,
  CATEGORY_COLORS,
  type HistoryEntry,
  type InferenceStatus,
} from '../types/classification'

const props = defineProps<{
  entries: HistoryEntry[]
  averageTime: number
  categoryCounts: Record<string, number>
  lastInferenceStatus: InferenceStatus
}>()

const total = computed(() => props.entries.length)

const maxCount = computed(() => {
  const counts = CATEGORIES.map((category) => props.categoryCounts[category] ?? 0)
  return Math.max(1, ...counts)
})

const lastLabel = computed(() => {
  if (props.lastInferenceStatus === 'success') return 'Sucesso'
  if (props.lastInferenceStatus === 'error') return 'Erro'
  return 'Aguardando'
})
</script>

<template>
  <section class="panel" aria-labelledby="metrics-title">
    <h2 id="metrics-title" class="panel-title">
      <Activity class="h-4 w-4 text-cyan-300" aria-hidden="true" />
      Indicadores de desempenho
    </h2>

    <div class="grid grid-cols-2 gap-3">
      <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
        <p class="flex items-center gap-1.5 text-xs text-slate-400">
          <ListChecks class="h-3.5 w-3.5" aria-hidden="true" />
          Total de classificações
        </p>
        <p class="mt-1 text-2xl font-bold text-white">{{ total }}</p>
      </div>
      <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
        <p class="flex items-center gap-1.5 text-xs text-slate-400">
          <Clock class="h-3.5 w-3.5" aria-hidden="true" />
          Tempo médio (API)
        </p>
        <p class="mt-1 text-2xl font-bold text-white">
          {{ total > 0 ? `${averageTime.toFixed(2)} ms` : '—' }}
        </p>
      </div>
    </div>

    <div class="mt-4">
      <p class="flex items-center gap-1.5 text-xs text-slate-400">
        <BarChart2 class="h-3.5 w-3.5" aria-hidden="true" />
        Distribuição por categoria (sessão)
      </p>
      <ul class="mt-2 space-y-2">
        <li v-for="category in CATEGORIES" :key="category" class="text-xs">
          <div class="flex items-center justify-between">
            <span class="font-medium" :style="{ color: CATEGORY_COLORS[category] }">
              {{ category }}
            </span>
            <span class="text-slate-400">{{ categoryCounts[category] ?? 0 }}</span>
          </div>
          <div class="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800">
            <div
              class="h-full rounded-full transition-all duration-500"
              :style="{
                width: `${((categoryCounts[category] ?? 0) / maxCount) * 100}%`,
                backgroundColor: CATEGORY_COLORS[category],
              }"
            ></div>
          </div>
        </li>
      </ul>
    </div>

    <p class="mt-4 text-xs text-slate-400">
      Estado da última inferência:
      <span
        class="font-semibold"
        :class="
          lastInferenceStatus === 'success'
            ? 'text-emerald-400'
            : lastInferenceStatus === 'error'
              ? 'text-red-400'
              : 'text-slate-300'
        "
      >
        {{ lastLabel }}
      </span>
    </p>
  </section>
</template>
