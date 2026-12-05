<script lang="ts">
let gdUid = 0
</script>

<script setup lang="ts">
const id = ++gdUid
const arrowId = `gd-arrow-${id}`
const arrowUrl = `url(#${arrowId})`
const overshootArrowId = `gd-overshoot-arrow-${id}`
const overshootArrowUrl = `url(#${overshootArrowId})`
</script>

<template>
  <svg
    class="gd-svg"
    viewBox="0 0 420 168"
    role="img"
    aria-label="Anschauung Gradientenabstieg: vom Zufallsstart in kleinen Schritten Richtung kleinerem Fehler, im Kontrast zu einer zu großen Lernrate, die über das Tal springt"
  >
    <defs>
      <marker :id="arrowId" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626" />
      </marker>
      <marker :id="overshootArrowId" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
      </marker>
    </defs>

    <!-- Axes -->
    <line x1="46" y1="16" x2="46" y2="140" stroke="#94a3b8" stroke-width="1.2" />
    <line x1="46" y1="140" x2="404" y2="140" stroke="#94a3b8" stroke-width="1.2" />
    <text x="14" y="80" class="gd-axis" transform="rotate(-90 14 80)">Fehler (Loss)</text>
    <text x="225" y="159" class="gd-axis">Gewicht (Stellschraube)</text>

    <!-- Loss curve: two valleys (left deep U, right shallower U) -->
    <path
      d="M 74 26 C 102 96, 134 128, 178 128 C 220 128, 234 62, 264 62 C 294 62, 300 96, 330 96 C 360 96, 378 72, 394 34"
      fill="none"
      stroke="#cbd5e1"
      stroke-width="2.5"
      stroke-linecap="round"
    />

    <!-- Overshoot arc: too large learning rate jumps over deep valley into shallower local valley -->
    <path
      d="M 96 60 Q 228 14 326 90"
      fill="none"
      stroke="#64748b"
      stroke-width="1.5"
      stroke-dasharray="4 3"
      :marker-end="overshootArrowUrl"
    />
    <!-- Landing point in shallower right valley -->
    <circle cx="330" cy="96" r="4" fill="#64748b" />
    <text x="248" y="17" class="gd-note">Zu große Lernrate → springt übers tiefe Tal</text>
    <text x="332" y="114" class="gd-note-left">flacheres Tal</text>
    <text x="332" y="124" class="gd-note-left">(höherer Fehler)</text>

    <!-- Tangent line at start showing slope (gradient) -->
    <line x1="78" y1="36" x2="118" y2="104" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="4 3" />
    <text x="128" y="78" class="gd-hint-amber">Gradient = Steigung</text>
    <text x="128" y="89" class="gd-hint-amber">(zeigt bergab)</text>

    <!-- Descent steps into deep left valley -->
    <path d="M 93 66 Q 104 86 116 98" fill="none" stroke="#dc2626" stroke-width="2" :marker-end="arrowUrl" />
    <path d="M 121 103 Q 134 114 145 119" fill="none" stroke="#dc2626" stroke-width="2" :marker-end="arrowUrl" />
    <path d="M 151 122 Q 162 126 172 127" fill="none" stroke="#dc2626" stroke-width="2" :marker-end="arrowUrl" />

    <!-- Points -->
    <circle cx="91" cy="61" r="5" fill="#dc2626" />
    <circle cx="118" cy="100" r="3.5" fill="#f87171" />
    <circle cx="148" cy="121" r="3.5" fill="#f87171" />
    <circle cx="178" cy="128" r="5" fill="#059669" />

    <!-- Labels -->
    <text x="92" y="36" class="gd-label-red">Zufallsstart</text>
    <text x="52" y="131" class="gd-hint-red">Schritt = Lernrate</text>
    <text x="188" y="132" class="gd-label-green">tieferes Tal</text>
  </svg>
</template>

<style scoped>
.gd-svg {
  width: 100%;
  max-width: 430px;
  height: auto;
  display: block;
  background: #fafafa;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}

.gd-axis {
  font-size: 10px;
  fill: #475569;
  font-weight: 600;
  text-anchor: middle;
}

.gd-label-red {
  font-size: 10px;
  fill: #b91c1c;
  font-weight: 700;
}

.gd-hint-red {
  font-size: 9.5px;
  fill: #dc2626;
  font-weight: 600;
}

.gd-hint-amber {
  font-size: 9.5px;
  fill: #b45309;
  font-weight: 600;
}

.gd-label-green {
  font-size: 10px;
  fill: #047857;
  font-weight: 700;
}

.gd-note {
  font-size: 9px;
  fill: #64748b;
  font-weight: 600;
  text-anchor: middle;
}

.gd-note-left {
  font-size: 8.5px;
  fill: #64748b;
  text-anchor: middle;
}
</style>
