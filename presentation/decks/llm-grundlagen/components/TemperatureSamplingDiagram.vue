<template>
  <div class="temp-sampling-wrapper">
    <svg
      viewBox="0 0 476 218"
      width="476"
      height="218"
      class="temp-sampling-svg"
      role="img"
      aria-label="Temperatur und Top-k auf denselben Logits für Der Hund"
    >
      <!-- CARD 1: T = 0,5 (fokussiert) -->
      <rect x="4" y="4" width="150" height="190" rx="9" fill="#ecfdf5" stroke="#10b981" stroke-width="1.4" />
      <text x="14" y="23" class="t-head" fill="#065f46">T = 0,5</text>
      <text x="144" y="23" text-anchor="end" class="t-sub" fill="#047857">fokussiert</text>
      <line x1="14" y1="31" x2="144" y2="31" stroke="#a7f3d0" stroke-width="1" />

      <!-- Bars T=0.5 (max bar width 64px = 100%) -->
      <g transform="translate(14, 42)">
        <text x="0" y="10" class="t-tok-b" fill="#065f46">rennt</text>
        <rect x="36" y="1" width="60" height="11" rx="2.5" fill="#d1fae5" />
        <rect x="36" y="1" width="47" height="11" rx="2.5" fill="#10b981" />
        <text x="130" y="10" text-anchor="end" class="t-pct-b" fill="#065f46">78,5 %</text>

        <text x="0" y="34" class="t-tok" fill="#334155">Der</text>
        <rect x="36" y="25" width="60" height="11" rx="2.5" fill="#d1fae5" />
        <rect x="36" y="25" width="8" height="11" rx="2.5" fill="#6ee7b7" />
        <text x="130" y="34" text-anchor="end" class="t-pct" fill="#475569">13,0 %</text>

        <text x="0" y="58" class="t-tok" fill="#334155">Katze</text>
        <rect x="36" y="49" width="60" height="11" rx="2.5" fill="#d1fae5" />
        <rect x="36" y="49" width="4" height="11" rx="2.5" fill="#6ee7b7" />
        <text x="130" y="58" text-anchor="end" class="t-pct" fill="#475569">5,8 %</text>

        <text x="0" y="82" class="t-tok" fill="#64748b">.</text>
        <rect x="36" y="73" width="60" height="11" rx="2.5" fill="#d1fae5" />
        <rect x="36" y="73" width="2" height="11" rx="2.5" fill="#a7f3d0" />
        <text x="130" y="82" text-anchor="end" class="t-pct" fill="#64748b">2,1 %</text>

        <text x="0" y="106" class="t-tok" fill="#64748b">Hund</text>
        <rect x="36" y="97" width="60" height="11" rx="2.5" fill="#d1fae5" />
        <rect x="36" y="97" width="1" height="11" rx="2.5" fill="#a7f3d0" />
        <text x="130" y="106" text-anchor="end" class="t-pct" fill="#64748b">0,5 %</text>
      </g>
      <text x="79" y="182" text-anchor="middle" class="t-foot" fill="#047857">Favorit dominiert stark</text>

      <!-- CARD 2: T = 1,0 (Standard) -->
      <rect x="163" y="4" width="150" height="190" rx="9" fill="#f8fafc" stroke="#64748b" stroke-width="1.4" />
      <text x="173" y="23" class="t-head" fill="#0f172a">T = 1,0</text>
      <text x="303" y="23" text-anchor="end" class="t-sub" fill="#475569">Standard</text>
      <line x1="173" y1="31" x2="303" y2="31" stroke="#cbd5e1" stroke-width="1" />

      <g transform="translate(173, 42)">
        <text x="0" y="10" class="t-tok-b" fill="#0f172a">rennt</text>
        <rect x="36" y="1" width="60" height="11" rx="2.5" fill="#e2e8f0" />
        <rect x="36" y="1" width="31" height="11" rx="2.5" fill="#334155" />
        <text x="130" y="10" text-anchor="end" class="t-pct-b" fill="#0f172a">51,9 %</text>

        <text x="0" y="34" class="t-tok" fill="#334155">Der</text>
        <rect x="36" y="25" width="60" height="11" rx="2.5" fill="#e2e8f0" />
        <rect x="36" y="25" width="13" height="11" rx="2.5" fill="#64748b" />
        <text x="130" y="34" text-anchor="end" class="t-pct" fill="#475569">21,1 %</text>

        <text x="0" y="58" class="t-tok" fill="#334155">Katze</text>
        <rect x="36" y="49" width="60" height="11" rx="2.5" fill="#e2e8f0" />
        <rect x="36" y="49" width="9" height="11" rx="2.5" fill="#64748b" />
        <text x="130" y="58" text-anchor="end" class="t-pct" fill="#475569">14,2 %</text>

        <text x="0" y="82" class="t-tok" fill="#64748b">.</text>
        <rect x="36" y="73" width="60" height="11" rx="2.5" fill="#e2e8f0" />
        <rect x="36" y="73" width="5" height="11" rx="2.5" fill="#94a3b8" />
        <text x="130" y="82" text-anchor="end" class="t-pct" fill="#64748b">8,6 %</text>

        <text x="0" y="106" class="t-tok" fill="#64748b">Hund</text>
        <rect x="36" y="97" width="60" height="11" rx="2.5" fill="#e2e8f0" />
        <rect x="36" y="97" width="3" height="11" rx="2.5" fill="#94a3b8" />
        <text x="130" y="106" text-anchor="end" class="t-pct" fill="#64748b">4,3 %</text>
      </g>
      <text x="238" y="182" text-anchor="middle" class="t-foot" fill="#475569">Normale Softmax-Werte</text>

      <!-- CARD 3: T = 1,5 (vielfältig + Top-k=3) -->
      <rect x="322" y="4" width="150" height="190" rx="9" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4" />
      <text x="332" y="23" class="t-head" fill="#92400e">T = 1,5</text>
      <text x="462" y="23" text-anchor="end" class="t-sub" fill="#b45309">vielfältig</text>
      <line x1="332" y1="31" x2="462" y2="31" stroke="#fde68a" stroke-width="1" />

      <g transform="translate(332, 42)">
        <text x="0" y="10" class="t-tok-b" fill="#92400e">rennt</text>
        <rect x="36" y="1" width="60" height="11" rx="2.5" fill="#fef3c7" />
        <rect x="36" y="1" width="24" height="11" rx="2.5" fill="#f59e0b" />
        <text x="130" y="10" text-anchor="end" class="t-pct-b" fill="#92400e">40,7 %</text>

        <text x="0" y="34" class="t-tok" fill="#78350f">Der</text>
        <rect x="36" y="25" width="60" height="11" rx="2.5" fill="#fef3c7" />
        <rect x="36" y="25" width="13" height="11" rx="2.5" fill="#fbbf24" />
        <text x="130" y="34" text-anchor="end" class="t-pct" fill="#78350f">22,3 %</text>

        <text x="0" y="58" class="t-tok" fill="#78350f">Katze</text>
        <rect x="36" y="49" width="60" height="11" rx="2.5" fill="#fef3c7" />
        <rect x="36" y="49" width="10" height="11" rx="2.5" fill="#fbbf24" />
        <text x="130" y="58" text-anchor="end" class="t-pct" fill="#78350f">17,1 %</text>

        <!-- Top-k = 3 cutoff line -->
        <line x1="-2" y1="68" x2="132" y2="68" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3 2.5" />
        <rect x="78" y="61" width="52" height="13" rx="3" fill="#fee2e2" />
        <text x="104" y="70.5" text-anchor="middle" class="t-cut" fill="#b91c1c">Top-k = 3</text>

        <text x="0" y="86" class="t-tok" fill="#94a3b8">.</text>
        <rect x="36" y="77" width="60" height="11" rx="2.5" fill="#f1f5f9" />
        <rect x="36" y="77" width="7" height="11" rx="2.5" fill="#cbd5e1" />
        <text x="130" y="86" text-anchor="end" class="t-pct" fill="#94a3b8">12,2 %</text>

        <text x="0" y="110" class="t-tok" fill="#94a3b8">Hund</text>
        <rect x="36" y="101" width="60" height="11" rx="2.5" fill="#f1f5f9" />
        <rect x="36" y="101" width="5" height="11" rx="2.5" fill="#cbd5e1" />
        <text x="130" y="110" text-anchor="end" class="t-pct" fill="#94a3b8">7,7 %</text>
      </g>
      <text x="397" y="182" text-anchor="middle" class="t-foot" fill="#b45309">Flacher · Top-k kappt Rest</text>

      <!-- Bottom caption -->
      <text x="238" y="211" text-anchor="middle" class="t-cap" fill="#64748b">
        Gleiche Logits („Der Hund …“) · Rangfolge bleibt gleich — Temperatur ändert nur die Schärfe
      </text>
    </svg>
  </div>
</template>

<style scoped>
.temp-sampling-wrapper {
  display: flex;
  justify-content: center;
  align-items: center;
  width: 100%;
}

.temp-sampling-svg {
  width: 100%;
  max-width: 500px;
  height: auto;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
}

.t-head {
  font-size: 12px;
  font-weight: 700;
}

.t-sub {
  font-size: 10px;
  font-weight: 600;
}

.t-tok {
  font-size: 10.5px;
  font-weight: 500;
}

.t-tok-b {
  font-size: 10.5px;
  font-weight: 700;
}

.t-pct {
  font-size: 9.5px;
  font-weight: 500;
}

.t-pct-b {
  font-size: 9.5px;
  font-weight: 700;
}

.t-cut {
  font-size: 8.5px;
  font-weight: 700;
}

.t-foot {
  font-size: 9.5px;
  font-weight: 600;
}

.t-cap {
  font-size: 9.5px;
  font-weight: 500;
}
</style>
