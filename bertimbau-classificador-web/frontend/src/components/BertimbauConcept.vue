<script setup lang="ts">
import { ArrowRight, BrainCircuit } from 'lucide-vue-next'

const stages = [
  { title: 'Entrada textual', detail: 'Frase do problema técnico' },
  { title: 'Tokens', detail: '[CLS], palavras/subpalavras, [SEP]' },
  { title: 'Embeddings', detail: 'Vetores densos por token' },
  { title: 'Transformer', detail: 'Atenção multi-cabeça e contexto' },
  { title: 'Representação contextual', detail: 'Vetor de [CLS] contextualizado' },
  { title: 'Camada de classificação', detail: '4 logits → softmax' },
]

const illustratedTokens = ['O', 'computador', 'não', 'liga', '[SEP]']
</script>

<template>
  <section class="panel" aria-labelledby="concept-title">
    <h2 id="concept-title" class="panel-title">
      <BrainCircuit class="h-4 w-4 text-cyan-300" aria-hidden="true" />
      Como o BERTimbau classifica (conceitual)
    </h2>

    <div class="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
      <div class="flex flex-wrap items-center gap-1.5" aria-label="Ilustração conceitual de tokens">
        <span
          v-for="token in illustratedTokens"
          :key="token"
          class="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 font-mono text-xs text-cyan-200"
        >
          {{ token }}
        </span>
      </div>
      <p class="mt-2 text-[11px] text-slate-500">
        Tokens ilustrativos de uma frase de exemplo; a tokenização efetiva depende do texto enviado.
      </p>
    </div>

    <ol class="mt-4 flex flex-wrap items-stretch gap-2">
      <li
        v-for="(stage, index) in stages"
        :key="stage.title"
        class="flex min-w-[150px] flex-1 items-center gap-2"
      >
        <div
          class="flex-1 rounded-lg border border-slate-800 bg-slate-950/70 p-3 transition-colors hover:border-cyan-500/40"
        >
          <p class="text-xs font-semibold text-slate-200">{{ stage.title }}</p>
          <p class="mt-1 text-[11px] text-slate-500">{{ stage.detail }}</p>
        </div>
        <ArrowRight
          v-if="index < stages.length - 1"
          class="hidden h-4 w-4 shrink-0 text-slate-600 sm:block"
          aria-hidden="true"
        />
      </li>
    </ol>

    <p class="mt-4 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 text-xs text-amber-200/90">
      Diagrama conceitual: os blocos representam o funcionamento geral de um modelo BERT para
      classificação. Não correspondem a ativações internas, pesos ou tempos medidos do modelo em
      execução. O BERTimbau usa representações contextuais — o mesmo token pode receber
      representações diferentes conforme o contexto — e não apenas correspondência de palavras-chave.
    </p>
  </section>
</template>
