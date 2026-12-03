<script setup lang="ts">
let cpUid = 0
const uid = ++cpUid
const arrGreen = `cp-arr-green-${uid}`
const arrPurple = `cp-arr-purple-${uid}`
const arrSlate = `cp-arr-slate-${uid}`
</script>

<template>
  <svg
    viewBox="0 0 430 190"
    class="cp-svg"
    role="img"
    aria-label="Trainings-Zeitstrahl mit best/ Checkpoint bei Epoche 16 und last/ Checkpoint bei Epoche 20"
  >
    <defs>
      <marker :id="arrGreen" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
        <path d="M 0 0 L 6 3 L 0 6 z" fill="#059669" />
      </marker>
      <marker :id="arrPurple" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
        <path d="M 0 0 L 6 3 L 0 6 z" fill="#7c3aed" />
      </marker>
      <marker :id="arrSlate" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
        <path d="M 0 0 L 6 3 L 0 6 z" fill="#64748b" />
      </marker>
    </defs>

    <!-- Timeline card -->
    <rect x="0" y="0" width="430" height="74" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
    <text x="12" y="16" class="cp-head" fill="#0f172a">Wann entsteht welcher Speicherstand? (Trainingsverlauf)</text>

    <!-- Overfitting segment highlight between Epoche 16 and 20 -->
    <rect x="256" y="28" width="114" height="24" rx="4" fill="#fef2f2" stroke="#fecaca" stroke-width="0.9" />
    <text x="313" y="38" text-anchor="middle" class="cp-warn" fill="#b91c1c">Overfitting</text>

    <!-- Main timeline line -->
    <line x1="48" y1="45" x2="364" y2="45" stroke="#64748b" stroke-width="1.8" :marker-end="`url(#${arrSlate})`" />

    <!-- Epoche 0 -->
    <circle cx="48" cy="45" r="5" fill="#94a3b8" stroke="#ffffff" stroke-width="1.5" />
    <text x="48" y="34" text-anchor="middle" class="cp-ep" fill="#475569">Epoche 0</text>
    <text x="48" y="62" text-anchor="middle" class="cp-sub" fill="#64748b">Zufallsstart</text>

    <!-- Epoche 16 (best/) -->
    <circle cx="256" cy="45" r="6" fill="#059669" stroke="#ffffff" stroke-width="1.5" />
    <text x="256" y="34" text-anchor="middle" class="cp-ep-bold" fill="#047857">Epoche 16</text>
    <text x="256" y="62" text-anchor="middle" class="cp-sub-bold" fill="#047857">bester Val-Loss</text>

    <!-- Epoche 20 (last/) -->
    <circle cx="370" cy="45" r="6" fill="#7c3aed" stroke="#ffffff" stroke-width="1.5" />
    <text x="370" y="34" text-anchor="middle" class="cp-ep-bold" fill="#6d28d9">Epoche 20</text>
    <text x="370" y="62" text-anchor="middle" class="cp-sub-bold" fill="#6d28d9">Ende / Abbruch</text>

    <!-- Connector arrows down to cards -->
    <path
      d="M 256 68 L 256 80 L 104 80 L 104 94"
      fill="none"
      stroke="#059669"
      stroke-width="1.4"
      :marker-end="`url(#${arrGreen})`"
    />
    <path
      d="M 370 68 L 370 80 L 326 80 L 326 94"
      fill="none"
      stroke="#7c3aed"
      stroke-width="1.4"
      :marker-end="`url(#${arrPurple})`"
    />

    <!-- Left Card: best/ -->
    <g transform="translate(0, 98)">
      <rect x="0" y="0" width="208" height="90" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.2" />
      <text x="12" y="19" class="cp-card-title" fill="#065f46">best/ — Für die Anwendung</text>
      <line x1="12" y1="26" x2="196" y2="26" stroke="#a7f3d0" stroke-width="1" />
      <text x="12" y="42" class="cp-bullet" fill="#1e293b">• Gespeichert: <tspan font-weight="700">Modellgewichte</tspan></text>
      <text x="12" y="57" class="cp-bullet" fill="#1e293b">• Schlank — kein Optimizer nötig</text>
      <text x="12" y="76" class="cp-goal" fill="#047857">→ Laden für Textgenerierung (Inferenz)</text>
    </g>

    <!-- Right Card: last/ -->
    <g transform="translate(222, 98)">
      <rect x="0" y="0" width="208" height="90" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2" />
      <text x="12" y="19" class="cp-card-title" fill="#5b21b6">last/ — Zum Weitertrainieren</text>
      <line x1="12" y1="26" x2="196" y2="26" stroke="#ddd6fe" stroke-width="1" />
      <text x="12" y="42" class="cp-bullet" fill="#1e293b">• Gespeichert: <tspan font-weight="700">Gewichte + Adam-Zustand</tspan></text>
      <text x="12" y="57" class="cp-bullet" fill="#1e293b">• Plus Fortschritt (Epoche / Schritt)</text>
      <text x="12" y="76" class="cp-goal" fill="#6d28d9">→ Nahtloses Resume nach Pause/Absturz</text>
    </g>
  </svg>
</template>

<style scoped>
.cp-svg {
  width: 100%;
  max-width: 450px;
  height: auto;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}

.cp-head {
  font-size: 9px;
  font-weight: 700;
}

.cp-warn {
  font-size: 8px;
  font-weight: 700;
}

.cp-ep {
  font-size: 8.5px;
  font-weight: 600;
}

.cp-ep-bold {
  font-size: 8.5px;
  font-weight: 700;
}

.cp-sub {
  font-size: 7.8px;
}

.cp-sub-bold {
  font-size: 7.8px;
  font-weight: 600;
}

.cp-card-title {
  font-size: 9.5px;
  font-weight: 700;
}

.cp-bullet {
  font-size: 8.3px;
}

.cp-goal {
  font-size: 8.3px;
  font-weight: 700;
}
</style>
