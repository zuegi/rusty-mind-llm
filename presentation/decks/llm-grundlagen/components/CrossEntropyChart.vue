<template>
  <svg
    class="ce-svg"
    viewBox="0 0 420 162"
    role="img"
    aria-label="Kurve der Cross-Entropy-Fehlerfunktion Loss gleich minus ln(p) für Wahrscheinlichkeiten von 0 bis 100 Prozent"
  >
    <!-- Subtle horizontal grid lines (Loss = 1, 2, 3) -->
    <line x1="46" y1="106" x2="396" y2="106" stroke="#f1f5f9" stroke-width="1" />
    <line x1="46" y1="76" x2="396" y2="76" stroke="#f1f5f9" stroke-width="1" />
    <line x1="46" y1="46" x2="396" y2="46" stroke="#f1f5f9" stroke-width="1" />

    <!-- Axes -->
    <line x1="46" y1="14" x2="46" y2="136" stroke="#94a3b8" stroke-width="1.2" />
    <line x1="46" y1="136" x2="404" y2="136" stroke="#94a3b8" stroke-width="1.2" />

    <!-- Y-axis ticks -->
    <text x="40" y="139" class="ce-tick" text-anchor="end">0</text>
    <text x="40" y="109" class="ce-tick" text-anchor="end">1</text>
    <text x="40" y="79" class="ce-tick" text-anchor="end">2</text>
    <text x="40" y="49" class="ce-tick" text-anchor="end">3</text>
    <text x="40" y="19" class="ce-tick" text-anchor="end">4</text>

    <!-- X-axis ticks -->
    <text x="46" y="147" class="ce-tick" text-anchor="middle">0 %</text>
    <text x="221" y="147" class="ce-tick" text-anchor="middle">50 %</text>
    <text x="396" y="147" class="ce-tick" text-anchor="middle">100 %</text>

    <!-- Axis titles -->
    <text x="14" y="76" class="ce-axis" transform="rotate(-90 14 76)">Fehler (Loss)</text>
    <text x="221" y="159" class="ce-axis">Wahrscheinlichkeit p für Zieltoken „rennt“</text>

    <!-- Exact curve y = -ln(p) for p in [0.02, 1.0] -->
    <path
      d="M 53.0 18.6 L 56.5 31.1 L 63.5 46.1 L 72.3 58.3 L 81.0 66.9 L 98.5 79.1 L 116.0 87.7 L 151.0 99.9 L 186.0 108.5 L 221.0 115.2 L 256.0 120.7 L 291.0 125.3 L 326.0 129.3 L 361.0 132.8 L 396.0 136.0"
      fill="none"
      stroke="#dc2626"
      stroke-width="2.4"
      stroke-linecap="round"
      stroke-linejoin="round"
    />

    <!-- Dashed guides to axes -->
    <line x1="63.5" y1="46.1" x2="63.5" y2="136" stroke="#fca5a5" stroke-width="1" stroke-dasharray="3 3" />
    <line x1="221" y1="115.2" x2="221" y2="136" stroke="#fcd34d" stroke-width="1" stroke-dasharray="3 3" />
    <line x1="361" y1="132.8" x2="361" y2="136" stroke="#6ee7b7" stroke-width="1" stroke-dasharray="3 3" />

    <!-- Marked points -->
    <circle cx="63.5" cy="46.1" r="4.5" fill="#dc2626" />
    <circle cx="221" cy="115.2" r="4.5" fill="#d97706" />
    <circle cx="361" cy="132.8" r="4.5" fill="#059669" />
    <circle cx="396" cy="136" r="3.5" fill="#059669" />

    <!-- Point labels -->
    <text x="73" y="45" class="ce-label-red">5 % → 3,00</text>
    <text x="73" y="56" class="ce-sub-red">steile Strafe bei p → 0</text>

    <text x="221" y="102" class="ce-label-amber" text-anchor="middle">50 % → 0,69</text>

    <line x1="342" y1="114" x2="358" y2="129" stroke="#6ee7b7" stroke-width="1" />
    <text x="340" y="111" class="ce-label-green" text-anchor="end">90 % → 0,11</text>

    <!-- Formula callout -->
    <rect x="242" y="18" width="154" height="36" rx="6" fill="#fef2f2" stroke="#fecaca" stroke-width="1" />
    <text x="319" y="33" class="ce-formula" text-anchor="middle">Loss = −ln(p)</text>
    <text x="319" y="46" class="ce-formula-sub" text-anchor="middle">Zufallsstart (1 / 50.257) ≈ 10,8</text>
  </svg>
</template>

<style scoped>
.ce-svg {
  width: 100%;
  max-width: 430px;
  height: auto;
  display: block;
  margin: 0 auto;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}
.ce-axis {
  font-size: 9.5px;
  fill: #475569;
  font-weight: 600;
  text-anchor: middle;
}
.ce-tick {
  font-size: 8.5px;
  fill: #64748b;
}
.ce-label-red {
  font-size: 9.5px;
  fill: #b91c1c;
  font-weight: 700;
}
.ce-sub-red {
  font-size: 8.5px;
  fill: #dc2626;
}
.ce-label-amber {
  font-size: 9.5px;
  fill: #b45309;
  font-weight: 700;
}
.ce-label-green {
  font-size: 9.5px;
  fill: #047857;
  font-weight: 700;
}
.ce-formula {
  font-size: 10.5px;
  fill: #991b1b;
  font-weight: 700;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.ce-formula-sub {
  font-size: 8px;
  fill: #64748b;
}
</style>
