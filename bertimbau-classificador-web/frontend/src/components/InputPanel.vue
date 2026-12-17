<script setup lang="ts">
import { Eraser, Loader2, Play, Sparkles } from 'lucide-vue-next'
import { computed, ref } from 'vue'
import { EXAMPLES, MODEL_OPTIONS, type ModelId } from '../types/classification'

const props = defineProps<{
  disabled: boolean
  maxChars: number
}>()

const emit = defineEmits<{
  submit: [text: string]
}>()

const model = defineModel<ModelId>({ required: true })

const text = ref('')
const selectedExample = ref(0)

const charCount = computed(() => text.value.length)
const wordCount = computed(() => {
  const trimmed = text.value.trim()
  return trimmed ? trimmed.split(/\s+/).length : 0
})
const overLimit = computed(() => charCount.value > props.maxChars)
const canSubmit = computed(
  () => !props.disabled && text.value.trim().length > 0 && !overLimit.value,
)

function submit() {
  if (!canSubmit.value) return
  emit('submit', text.value)
}

function clear() {
  text.value = ''
}

function loadExample() {
  const example = EXAMPLES[selectedExample.value]
  if (example) text.value = example.text
}
</script>

<template>
  <section class="panel" aria-labelledby="input-title">
    <h2 id="input-title" class="panel-title">
      <Sparkles class="h-4 w-4 text-cyan-300" aria-hidden="true" />
      Descrição do problema
    </h2>

    <div class="mb-4">
      <label for="model-select" class="mb-2 block text-sm text-slate-400">
        Modelo de inferência
      </label>
      <select
        id="model-select"
        v-model="model"
        class="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
        :disabled="disabled"
      >
        <option v-for="option in MODEL_OPTIONS" :key="option.id" :value="option.id">
          {{ option.label }}
        </option>
      </select>
      <p v-if="model === 'base'" class="mt-2 text-xs text-amber-300/90">
        O modelo original é o BERTimbau sem fine-tuning: o classificador foi inicializado
        aleatoriamente e os resultados tendem a ser ruins, mas a inferência é real.
      </p>
    </div>

    <label for="problem-input" class="mb-2 block text-sm text-slate-400">
      Descreva o problema técnico para classificação
    </label>
    <textarea
      id="problem-input"
      v-model="text"
      rows="5"
      :maxlength="maxChars + 500"
      placeholder="Ex.: O computador não liga e não apresenta nenhum sinal de funcionamento."
      class="w-full resize-y rounded-lg border bg-slate-950/80 p-3 text-sm text-slate-100 placeholder:text-slate-600 focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
      :class="overLimit ? 'border-red-500/60' : 'border-slate-700'"
      :disabled="disabled"
      aria-describedby="char-counter"
    ></textarea>

    <div class="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
      <span id="char-counter" :class="overLimit ? 'text-red-400' : ''">
        {{ charCount }} caracteres · {{ wordCount }} palavras (limite: {{ maxChars }})
      </span>
      <div class="flex items-center gap-2">
        <label for="example-select" class="sr-only">Selecionar exemplo</label>
        <select
          id="example-select"
          v-model.number="selectedExample"
          class="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
          :disabled="disabled"
        >
          <option v-for="(example, index) in EXAMPLES" :key="example.label" :value="index">
            {{ example.label }}
          </option>
        </select>
        <button type="button" class="btn-secondary !px-3 !py-1.5 text-xs" :disabled="disabled" @click="loadExample">
          Carregar exemplo
        </button>
      </div>
    </div>

    <div class="mt-4 flex flex-wrap items-center gap-3">
      <button type="button" class="btn-primary min-w-[190px]" :disabled="!canSubmit" @click="submit">
        <Loader2 v-if="disabled" class="h-4 w-4 animate-spin" aria-hidden="true" />
        <Play v-else class="h-4 w-4" aria-hidden="true" />
        {{ disabled ? 'Classificando...' : 'Classificar problema' }}
      </button>
      <button type="button" class="btn-secondary" :disabled="disabled" @click="clear">
        <Eraser class="h-4 w-4" aria-hidden="true" />
        Limpar
      </button>
    </div>
  </section>
</template>
