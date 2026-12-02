<script setup lang="ts">
const bars = [
  { label: 'Ohne Regularisierung', val: 28.6, display: '28,6', color: '#dc2626', bold: false },
  { label: 'Weight Decay', val: 20.8, display: '20,8', color: '#f59e0b', bold: false },
  { label: 'Dropout (20 %)', val: 15.8, display: '15,8', color: '#2563eb', bold: false },
  { label: 'Beides zusammen', val: 14.6, display: '14,6 (−49 %)', color: '#059669', bold: true },
]

const maxVal = 30
const barStartX = 132
const barMaxW = 205
const barW = (v: number) => ((v / maxVal) * barMaxW).toFixed(1)
</script>

<template>
  <svg
    viewBox="0 0 430 236"
    class="reg-svg"
    role="img"
    aria-label="Regularisierung: Weight Decay, Dropout und gemessener Validierungs-Loss"
  >
    <!-- Panel 1: Weight Decay -->
    <g transform="translate(0, 0)">
      <rect x="0" y="0" width="208" height="106" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
      <text x="104" y="16" text-anchor="middle" class="rg-title" fill="#0f172a">1. Weight Decay (AdamW)</text>

      <!-- Baseline -->
      <line x1="22" y1="74" x2="186" y2="74" stroke="#94a3b8" stroke-width="1" />

      <!-- 5 weight bars (extreme ones dashed red -> shrunk green) -->
      <rect x="32" y="54" width="18" height="20" rx="2" fill="#94a3b8" />
      <rect x="64" y="26" width="18" height="48" rx="2" fill="#fee2e2" stroke="#dc2626" stroke-width="1" stroke-dasharray="3 2" />
      <rect x="64" y="48" width="18" height="26" rx="2" fill="#0d9488" />
      <text x="73" y="41" text-anchor="middle" class="rg-arrow" fill="#dc2626">↓</text>

      <rect x="96" y="58" width="18" height="16" rx="2" fill="#94a3b8" />

      <rect x="128" y="30" width="18" height="44" rx="2" fill="#fee2e2" stroke="#dc2626" stroke-width="1" stroke-dasharray="3 2" />
      <rect x="128" y="50" width="18" height="24" rx="2" fill="#0d9488" />
      <text x="137" y="43" text-anchor="middle" class="rg-arrow" fill="#dc2626">↓</text>

      <rect x="160" y="52" width="18" height="22" rx="2" fill="#94a3b8" />

      <text x="104" y="88" text-anchor="middle" class="rg-sub" fill="#475569">Zieht Gewichte leicht Richtung 0</text>
      <text x="104" y="99" text-anchor="middle" class="rg-sol" fill="#0f766e">→ bremst extreme Einzelgewichte</text>
    </g>

    <!-- Panel 2: Dropout -->
    <g transform="translate(222, 0)">
      <rect x="0" y="0" width="208" height="106" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
      <text x="104" y="16" text-anchor="middle" class="rg-title" fill="#0f172a">2. Dropout (20 % im Training)</text>

      <!-- Active connections -->
      <g stroke="#93c5fd" stroke-width="1">
        <line x1="46" y1="34" x2="104" y2="28" />
        <line x1="46" y1="34" x2="104" y2="62" />
        <line x1="46" y1="52" x2="104" y2="28" />
        <line x1="46" y1="52" x2="104" y2="62" />
        <line x1="46" y1="70" x2="104" y2="62" />
        <line x1="104" y1="28" x2="162" y2="34" />
        <line x1="104" y1="28" x2="162" y2="52" />
        <line x1="104" y1="62" x2="162" y2="52" />
        <line x1="104" y1="62" x2="162" y2="70" />
      </g>

      <!-- Dropped connections -->
      <g stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="2.5 2">
        <line x1="46" y1="34" x2="104" y2="45" />
        <line x1="46" y1="52" x2="104" y2="45" />
        <line x1="104" y1="45" x2="162" y2="34" />
        <line x1="104" y1="45" x2="162" y2="52" />
      </g>

      <!-- Layer 1 nodes -->
      <circle cx="46" cy="34" r="5" fill="#2563eb" />
      <circle cx="46" cy="52" r="5" fill="#2563eb" />
      <circle cx="46" cy="70" r="5" fill="#2563eb" />

      <!-- Layer 2 nodes (middle one dropped) -->
      <circle cx="104" cy="28" r="5" fill="#0d9488" />
      <circle cx="104" cy="45" r="5.5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="2 1.5" />
      <text x="104" y="48.2" text-anchor="middle" class="rg-x" fill="#dc2626">×</text>
      <circle cx="104" cy="62" r="5" fill="#0d9488" />

      <!-- Layer 3 nodes -->
      <circle cx="162" cy="34" r="5" fill="#2563eb" />
      <circle cx="162" cy="52" r="5" fill="#2563eb" />
      <circle cx="162" cy="70" r="5" fill="#2563eb" />

      <text x="104" y="88" text-anchor="middle" class="rg-sub" fill="#475569">Zufällige Knoten aus → kein Solo-Pfad</text>
      <text x="104" y="99" text-anchor="middle" class="rg-sol" fill="#1d4ed8">Bei Inferenz immer ausgeschaltet</text>
    </g>

    <!-- Bottom: Measured Validation Loss Bar Chart -->
    <g transform="translate(0, 116)">
      <rect x="0" y="0" width="430" height="120" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
      <text x="12" y="17" class="rg-chart-head" fill="#0f172a">
        Messung am Mini-Modell — Validierungs-Loss (Ø 3 Läufe, niedriger = besser)
      </text>

      <g v-for="(b, idx) in bars" :key="b.label" :transform="`translate(0, ${28 + idx * 19})`">
        <text
          x="124"
          y="10.5"
          text-anchor="end"
          :class="b.bold ? 'rg-bar-label-bold' : 'rg-bar-label'"
          :fill="b.bold ? '#0f172a' : '#334155'"
        >
          {{ b.label }}
        </text>
        <rect :x="barStartX" y="1" :width="barMaxW" height="12" rx="3" fill="#f1f5f9" />
        <rect :x="barStartX" y="1" :width="barW(b.val)" height="12" rx="3" :fill="b.color" />
        <text
          :x="barStartX + Number(barW(b.val)) + 6"
          y="10.5"
          :class="b.bold ? 'rg-val-bold' : 'rg-val'"
          :fill="b.bold ? '#047857' : '#334155'"
        >
          {{ b.display }}
        </text>
      </g>

      <text x="12" y="112" class="rg-note" fill="#64748b">
        Trainings-Loss steigt dabei leicht (0,007 → 0,092) — genau gewünscht: weniger Auswendiglernen.
      </text>
    </g>
  </svg>
</template>

<style scoped>
.reg-svg {
  width: 100%;
  max-width: 450px;
  height: auto;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}

.rg-title {
  font-size: 9.2px;
  font-weight: 700;
}

.rg-sub {
  font-size: 8px;
}

.rg-sol {
  font-size: 8px;
  font-weight: 700;
}

.rg-arrow {
  font-size: 11px;
  font-weight: 700;
}

.rg-x {
  font-size: 9.5px;
  font-weight: 700;
}

.rg-chart-head {
  font-size: 9px;
  font-weight: 700;
}

.rg-bar-label {
  font-size: 8.5px;
}

.rg-bar-label-bold {
  font-size: 8.5px;
  font-weight: 700;
}

.rg-val {
  font-size: 8.5px;
  font-weight: 600;
}

.rg-val-bold {
  font-size: 8.5px;
  font-weight: 700;
}

.rg-note {
  font-size: 7.8px;
}
</style>
