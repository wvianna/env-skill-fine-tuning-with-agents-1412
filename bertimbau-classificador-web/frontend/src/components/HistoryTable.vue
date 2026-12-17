<script setup lang="ts">
import { History, Trash2 } from 'lucide-vue-next'
import { CATEGORY_COLORS, MODEL_OPTIONS, type HistoryEntry, type ModelId } from '../types/classification'

defineProps<{
  entries: HistoryEntry[]
}>()

const emit = defineEmits<{
  clear: []
}>()

function formatTime(date: Date): string {
  return date.toLocaleTimeString('pt-BR', { hour12: false })
}

function modelShortLabel(id: ModelId): string {
  return MODEL_OPTIONS.find((option) => option.id === id)?.shortLabel ?? id
}
</script>

<template>
  <section class="panel" aria-labelledby="history-title">
    <div class="mb-4 flex flex-wrap items-center justify-between gap-2">
      <h2 id="history-title" class="panel-title !mb-0">
        <History class="h-4 w-4 text-cyan-300" aria-hidden="true" />
        Histórico da sessão
        <span class="rounded-full bg-slate-800 px-2 py-0.5 text-xs font-normal text-slate-300">
          {{ entries.length }} {{ entries.length === 1 ? 'classificação' : 'classificações' }}
        </span>
      </h2>
      <button
        type="button"
        class="btn-secondary !px-3 !py-1.5 text-xs"
        :disabled="entries.length === 0"
        @click="emit('clear')"
      >
        <Trash2 class="h-3.5 w-3.5" aria-hidden="true" />
        Limpar histórico
      </button>
    </div>

    <div v-if="entries.length === 0" class="rounded-lg border border-dashed border-slate-800 p-6 text-center text-sm text-slate-500">
      Nenhuma classificação realizada nesta sessão.
    </div>

    <div v-else class="overflow-x-auto">
      <table class="w-full min-w-[760px] text-left text-sm">
        <thead class="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-400">
          <tr>
            <th scope="col" class="py-2 pr-3 font-medium">Horário</th>
            <th scope="col" class="py-2 pr-3 font-medium">Problema</th>
            <th scope="col" class="py-2 pr-3 font-medium">Modelo</th>
            <th scope="col" class="py-2 pr-3 font-medium">Categoria</th>
            <th scope="col" class="py-2 pr-3 font-medium">Confiança</th>
            <th scope="col" class="py-2 font-medium">Tempo</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-slate-800/70">
          <tr v-for="entry in entries" :key="entry.id" class="align-middle">
            <td class="py-2 pr-3 font-mono text-xs text-slate-400">
              {{ formatTime(entry.timestamp) }}
            </td>
            <td class="max-w-xs py-2 pr-3">
              <span class="block truncate text-slate-200" :title="entry.text">
                {{ entry.text }}
              </span>
            </td>
            <td class="py-2 pr-3">
              <span
                class="inline-flex items-center rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-xs text-slate-300"
              >
                {{ modelShortLabel(entry.model) }}
              </span>
            </td>
            <td class="py-2 pr-3">
              <span
                class="inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-semibold"
                :style="{
                  color: CATEGORY_COLORS[entry.predicted_class],
                  borderColor: `${CATEGORY_COLORS[entry.predicted_class]}66`,
                  backgroundColor: `${CATEGORY_COLORS[entry.predicted_class]}14`,
                }"
              >
                {{ entry.predicted_class }}
              </span>
            </td>
            <td class="py-2 pr-3 text-slate-200">{{ (entry.confidence * 100).toFixed(2) }}%</td>
            <td class="py-2 font-mono text-xs text-slate-300">
              {{ entry.inference_time_ms.toFixed(2) }} ms
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
