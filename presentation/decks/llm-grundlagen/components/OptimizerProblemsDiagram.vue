<script lang="ts">
let opUid = 0
</script>

<script setup lang="ts">
const uid = ++opUid
const redArrow = `op-red-${uid}`
const greenArrow = `op-green-${uid}`
</script>

<template>
  <svg
    class="op-svg"
    viewBox="0 0 432 132"
    role="img"
    aria-label="Drei Optimierungsprobleme und Lösungen: Zickzack bei ungleichen Hängen (Adam), Lernraten-Plan mit Warmup und Absenkung, sowie gekappter Ausreißer-Schritt (Gradient Clipping)"
  >
    <defs>
      <marker :id="redArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626" />
      </marker>
      <marker :id="greenArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
      </marker>
    </defs>

    <!-- Panel 1: Ungleiche Hänge → Adam -->
    <g transform="translate(0, 0)">
      <rect x="1" y="1" width="136" height="130" rx="8" fill="#fff5f5" stroke="#fecaca" stroke-width="1" />
      <text x="69" y="17" class="op-title-red" text-anchor="middle">1. Ungleiche Hänge</text>

      <!-- Narrow elongated contour ellipses (steep vertical, flat horizontal) -->
      <ellipse cx="106" cy="66" rx="22" ry="9" fill="none" stroke="#e2e8f0" stroke-width="1" />
      <ellipse cx="94" cy="66" rx="38" ry="18" fill="none" stroke="#e2e8f0" stroke-width="1" />
      <ellipse cx="78" cy="66" rx="56" ry="28" fill="none" stroke="#e2e8f0" stroke-width="1" />
      <circle cx="114" cy="66" r="3.5" fill="#059669" />

      <!-- Fixed step zigzag (red) -->
      <polyline
        points="20,44 40,86 60,48 78,82 95,55"
        fill="none"
        stroke="#dc2626"
        stroke-width="1.6"
        stroke-dasharray="3 2"
      />
      <!-- Adam smooth path (green) -->
      <path
        d="M 20 44 Q 58 67 109 66"
        fill="none"
        stroke="#059669"
        stroke-width="2"
        :marker-end="`url(#${greenArrow})`"
      />
      <circle cx="20" cy="44" r="3" fill="#dc2626" />

      <text x="69" y="108" class="op-sub-red" text-anchor="middle">Fest: Zickzack</text>
      <text x="69" y="121" class="op-sub-green" text-anchor="middle">→ Adam: direkt ins Tal</text>
    </g>

    <!-- Panel 2: Start vs. Ende → Schedule -->
    <g transform="translate(147, 0)">
      <rect x="1" y="1" width="138" height="130" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
      <text x="70" y="17" class="op-title" text-anchor="middle">2. Start vs. Ende</text>

      <!-- Axes -->
      <line x1="20" y1="30" x2="20" y2="92" stroke="#94a3b8" stroke-width="1" />
      <line x1="20" y1="92" x2="126" y2="92" stroke="#94a3b8" stroke-width="1" />
      <text x="14" y="61" class="op-micro" text-anchor="middle" transform="rotate(-90 14 61)">Lernrate</text>

      <!-- Warmup + Decay curve -->
      <path
        d="M 20 90 L 42 38 Q 74 44 122 86"
        fill="none"
        stroke="#2563eb"
        stroke-width="2.2"
        stroke-linecap="round"
      />
      <!-- Warmup divider -->
      <line x1="42" y1="36" x2="42" y2="92" stroke="#93c5fd" stroke-width="1" stroke-dasharray="2 2" />

      <text x="31" y="34" class="op-micro-blue" text-anchor="middle">Warmup</text>
      <text x="98" y="46" class="op-micro-slate" text-anchor="middle">Feinarbeit</text>

      <text x="70" y="108" class="op-sub-slate" text-anchor="middle">Erst vorsichtig hoch,</text>
      <text x="70" y="121" class="op-sub-blue" text-anchor="middle">→ später absenken</text>
    </g>

    <!-- Panel 3: Ausreißer → Gradient Clipping -->
    <g transform="translate(296, 0)">
      <rect x="1" y="1" width="135" height="130" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />
      <text x="68" y="17" class="op-title" text-anchor="middle">3. Ausreißer</text>

      <!-- Baseline -->
      <line x1="16" y1="92" x2="120" y2="92" stroke="#94a3b8" stroke-width="1" />

      <!-- Clipping limit dashed line -->
      <line x1="16" y1="58" x2="120" y2="58" stroke="#059669" stroke-width="1.3" stroke-dasharray="4 2" />
      <text x="118" y="53" class="op-micro-green" text-anchor="end">Limit</text>

      <!-- Normal steps -->
      <rect x="22" y="74" width="13" height="18" rx="2" fill="#94a3b8" />
      <rect x="42" y="68" width="13" height="24" rx="2" fill="#94a3b8" />

      <!-- Outlier spike: unclipped part (red dashed) + clipped part (green) -->
      <rect x="64" y="30" width="15" height="28" rx="2" fill="#fee2e2" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3 2" />
      <rect x="64" y="58" width="15" height="34" rx="2" fill="#059669" />

      <!-- Next normal step -->
      <rect x="88" y="72" width="13" height="20" rx="2" fill="#94a3b8" />

      <text x="68" y="108" class="op-sub-red" text-anchor="middle">Riesiger Gradient</text>
      <text x="68" y="121" class="op-sub-green" text-anchor="middle">→ Clipping kappt ihn</text>
    </g>
  </svg>
</template>

<style scoped>
.op-svg {
  width: 100%;
  max-width: 450px;
  height: auto;
  display: block;
  margin: 0 auto;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}
.op-title {
  font-size: 9.5px;
  font-weight: 700;
  fill: #1e293b;
}
.op-title-red {
  font-size: 9.5px;
  font-weight: 700;
  fill: #991b1b;
}
.op-sub-red {
  font-size: 8.5px;
  font-weight: 600;
  fill: #dc2626;
}
.op-sub-green {
  font-size: 8.5px;
  font-weight: 700;
  fill: #047857;
}
.op-sub-blue {
  font-size: 8.5px;
  font-weight: 700;
  fill: #1d4ed8;
}
.op-sub-slate {
  font-size: 8.5px;
  fill: #475569;
}
.op-micro {
  font-size: 7.5px;
  fill: #64748b;
}
.op-micro-blue {
  font-size: 7.5px;
  font-weight: 700;
  fill: #1d4ed8;
}
.op-micro-slate {
  font-size: 7.5px;
  fill: #475569;
}
.op-micro-green {
  font-size: 7.5px;
  font-weight: 700;
  fill: #047857;
}
</style>
