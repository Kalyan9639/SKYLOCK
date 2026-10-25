/**
 * Quadrant 3: Explainable AI (XAI) Cognitive Telemetry Monitor.
 * Visualizes:
 * - 18-Sub-Band Bandit priority scores (D-UCB / SW-UCB / dTS).
 * - Shannon Entropy Decoy Detector (unmasking the C-Band jammer).
 * - SDIF PRI pulse arrival prediction tracker.
 * - Hardware VCO settling lag meter.
 */

class XaiBrainView {
  constructor(barsContainerId, entropyGaugeId, vcoMeterId) {
    this.barsContainer = document.getElementById(barsContainerId);
    this.entropyGauge = document.getElementById(entropyGaugeId);
    this.vcoMeter = document.getElementById(vcoMeterId);
    this.initBars();
  }

  initBars() {
    this.barsContainer.innerHTML = '';
    this.barElements = [];
    for (let i = 1; i <= 18; i++) {
      const col = document.createElement('div');
      col.className = 'bandit-col';

      const bar = document.createElement('div');
      bar.className = 'bandit-bar';
      bar.style.height = '4px';

      const label = document.createElement('div');
      label.className = 'bandit-col-label';
      label.textContent = `B${i}`;

      col.appendChild(bar);
      col.appendChild(label);
      this.barsContainer.appendChild(col);
      this.barElements.push(bar);
    }
  }

  render(state) {
    const xai = state.xai_brain || {};
    const activeScanner = state.active_scanner || {};
    const scores = xai.bandit_scores || [];
    const activeSubBand = activeScanner.current_sub_band || 1;

    // 1. Update Bandit Bars
    const maxScore = Math.max(...scores, 1.0);
    this.barElements.forEach((bar, idx) => {
      const score = scores[idx] || 0.0;
      const heightPercent = Math.max(4, Math.min(100, (score / maxScore) * 100));
      bar.style.height = `${heightPercent}%`;

      if (idx + 1 === activeSubBand) {
        bar.className = 'bandit-bar active-arm';
      } else {
        bar.className = 'bandit-bar';
      }
      bar.title = `Sub-Band ${idx + 1}: Score = ${score.toFixed(3)}`;
    });

    // 2. Update Shannon Entropy Decoy Gauge
    if (this.entropyGauge) {
      const entropy = xai.c_band_entropy !== undefined ? xai.c_band_entropy : 1.0;
      const isSuppressed = xai.is_decoy_suppressed || false;

      let badgeHtml = '';
      if (isSuppressed) {
        badgeHtml = `<span style="color: #ef4444; font-weight: 800;">DECOY DETECTED (95% DISCOUNT)</span>`;
      } else {
        badgeHtml = `<span style="color: #10b981;">NO ACTIVE DECEPTION</span>`;
      }

      this.entropyGauge.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
          <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">SHANNON ENTROPY (C-BAND):</span>
          <span style="font-size: 12px; font-weight: 700; font-family: monospace; color: #fff;">${entropy.toFixed(3)}</span>
        </div>
        <div style="background: rgba(255,255,255,0.08); height: 6px; border-radius: 3px; overflow: hidden; margin-bottom: 6px;">
          <div style="background: ${isSuppressed ? '#ef4444' : '#10b981'}; width: ${(entropy * 100).toFixed(0)}%; height: 100%; transition: width 0.2s;"></div>
        </div>
        <div style="font-size: 10px; font-family: monospace;">${badgeHtml}</div>
      `;
    }

    // 3. Update VCO Lag Meter
    if (this.vcoMeter) {
      const vcoLag = (activeScanner.vco_lag_fraction || 0.15) * 100;
      const effectiveListen = 100 - vcoLag;
      this.vcoMeter.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
          <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">VCO SETTLING PENALTY:</span>
          <span style="font-size: 12px; font-weight: 700; font-family: monospace; color: ${vcoLag > 25 ? '#ef4444' : '#06b6d4'};">${vcoLag.toFixed(1)}%</span>
        </div>
        <div style="background: rgba(255,255,255,0.08); height: 6px; border-radius: 3px; overflow: hidden; margin-bottom: 6px;">
          <div style="background: ${vcoLag > 25 ? '#ef4444' : '#06b6d4'}; width: ${vcoLag.toFixed(0)}%; height: 100%; transition: width 0.2s;"></div>
        </div>
        <div style="font-size: 10px; color: #94a3b8; font-family: monospace;">Effective Listening Duty: <strong style="color: #fff;">${effectiveListen.toFixed(1)}%</strong></div>
      `;
    }
  }
}
