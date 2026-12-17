<script setup lang="ts">
import { BarChart3 } from 'lucide-vue-next'
import * as echarts from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { onMounted, onUnmounted, ref, watch } from 'vue'
import {
  CATEGORIES,
  CATEGORY_COLORS,
  type ClassificationResult,
} from '../types/classification'

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer])

const props = defineProps<{
  result: ClassificationResult | null
}>()

const chartEl = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null
let resizeObserver: ResizeObserver | null = null

function renderChart() {
  if (!chart) return
  if (!props.result) {
    chart.clear()
    return
  }
  const { probabilities, predicted_class } = props.result
  const data = CATEGORIES.map((category) => {
    const percent = Math.round(probabilities[category] * 10000) / 100
    const isWinner = category === predicted_class
    return {
      name: category,
      value: percent,
      itemStyle: {
        color: CATEGORY_COLORS[category],
        opacity: isWinner ? 1 : 0.5,
        borderRadius: [0, 4, 4, 0],
      },
      label: {
        show: true,
        position: 'right',
        formatter: '{c}%',
        color: isWinner ? '#f8fafc' : '#94a3b8',
        fontWeight: isWinner ? 700 : 400,
      },
    }
  })
  chart.setOption({
    animationDuration: 600,
    grid: { left: 120, right: 60, top: 10, bottom: 10 },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0' },
      formatter: '{b}<br/>Probabilidade: <b>{c}%</b>',
    },
    xAxis: {
      type: 'value',
      min: 0,
      max: 100,
      axisLabel: { color: '#64748b', formatter: '{value}%' },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'category',
      inverse: true,
      data: CATEGORIES,
      axisLabel: { color: '#cbd5e1', fontWeight: 600 },
      axisLine: { lineStyle: { color: '#334155' } },
      axisTick: { show: false },
    },
    series: [
      {
        type: 'bar',
        barWidth: 26,
        data,
        emphasis: { itemStyle: { opacity: 1 } },
      },
    ],
  })
}

onMounted(() => {
  if (!chartEl.value) return
  chart = echarts.init(chartEl.value)
  renderChart()
  resizeObserver = new ResizeObserver(() => chart?.resize())
  resizeObserver.observe(chartEl.value)
})

watch(() => props.result, renderChart, { deep: true })

onUnmounted(() => {
  resizeObserver?.disconnect()
  chart?.dispose()
  chart = null
})
</script>

<template>
  <section class="panel" aria-labelledby="chart-title">
    <h2 id="chart-title" class="panel-title">
      <BarChart3 class="h-4 w-4 text-cyan-300" aria-hidden="true" />
      Distribuição de probabilidades
    </h2>
    <div class="relative h-64 w-full">
      <div ref="chartEl" class="h-full w-full" aria-hidden="true"></div>
      <p
        v-if="!result"
        class="absolute inset-0 flex items-center justify-center text-sm text-slate-500"
      >
        Sem probabilidades para exibir.
      </p>
    </div>
    <p class="mt-2 text-xs text-slate-500">
      Valores reais retornados pela API (softmax sobre os logits do modelo). A barra mais
      destacada corresponde à classe prevista.
    </p>
  </section>
</template>
