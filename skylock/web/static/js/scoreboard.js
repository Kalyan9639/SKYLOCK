/**
 * Quadrant 4: Live Duel Scorecard & Intercept Log View.
 * Renders head-to-head comparison metrics:
 * - Traditional Round-Robin (1 -> 360)
 * - Unconstrained Pure AI (Greedy)
 * - SKYLOCK 60/40 Cognitive Scanner
 * And displays the recent intercepted pulses log table.
 */

class ScoreboardView {
  constructor(cardsContainerId, tableBodyId) {
    this.cardsContainer = document.getElementById(cardsContainerId);
    this.tableBody = document.getElementById(tableBodyId);
  }

  render(state) {
    const duel = state.duel_summary || {};
    const activeKey = (state.active_scanner && state.active_scanner.mode_key) || 'skylock_ducb';

    // 1. Update Duel Cards
    const configs = [
      { key: 'round_robin', title: '1. Traditional Round-Robin', data: duel.round_robin },
      { key: 'pure_ai', title: '2. Unconstrained Pure AI', data: duel.pure_ai },
      { key: 'skylock', title: '3. SKYLOCK 60/40 Cognitive', data: duel.skylock },
    ];

    let cardsHtml = '';
    configs.forEach(cfg => {
      const d = cfg.data || { threat_poi: 0, xband_poi: 0, decoy_dwell: 0, vco_loss: 0, missile_latency_ms: null, status: 'WAITING' };
      const isActive = (
        (cfg.key === 'round_robin' && activeKey === 'round_robin') ||
        (cfg.key === 'pure_ai' && activeKey === 'pure_ai') ||
        (cfg.key === 'skylock' && activeKey.startsWith('skylock'))
      );

      let badgeClass = 'survived';
      if (d.status.includes('DESTROYED') || d.status.includes('TIMEOUT')) badgeClass = 'destroyed';
      if (d.status.includes('TRAPPED')) badgeClass = 'trapped';

      cardsHtml += `
        <div class="duel-card ${isActive ? 'active-target' : ''}">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <span class="duel-title">${cfg.title}</span>
            <span class="duel-status-badge ${badgeClass}">${d.status}</span>
          </div>
          <div class="duel-stat-row">
            <span>Threat POI:</span>
            <span>${d.threat_poi}%</span>
          </div>
          <div class="duel-stat-row">
            <span>X-Band Agile POI:</span>
            <span style="color: ${d.xband_poi > 20 ? '#10b981' : '#f1f5f9'};">${d.xband_poi}%</span>
          </div>
          <div class="duel-stat-row">
            <span>Missile Pop-Up Latency:</span>
            <span style="color: ${d.missile_latency_ms ? (d.missile_latency_ms <= 30 ? '#10b981' : '#ef4444') : '#94a3b8'};">
              ${d.missile_latency_ms ? d.missile_latency_ms + ' ms' : 'NOT DETECTED'}
            </span>
          </div>
          <div class="duel-stat-row">
            <span>Decoy Jammer Dwell:</span>
            <span style="color: ${d.decoy_dwell > 20 ? '#ef4444' : '#94a3b8'};">${d.decoy_dwell}%</span>
          </div>
          <div class="duel-stat-row">
            <span>VCO Lag Loss:</span>
            <span>${d.vco_loss}%</span>
          </div>
        </div>
      `;
    });
    this.cardsContainer.innerHTML = cardsHtml;

    // 2. Update Recent Intercepts Table
    const intercepts = (state.battlefield && state.battlefield.recent_intercepts) || [];
    let rowsHtml = '';
    if (intercepts.length === 0) {
      rowsHtml = `<tr><td colspan="6" style="text-align: center; color: #64748b; padding: 16px;">Awaiting pulse interceptions...</td></tr>`;
    } else {
      [...intercepts].reverse().forEach(p => {
        let emName = p.emitter_id.replace(/_/g, ' ');
        if (p.emitter_id === 'fire_control_x_band') emName = '<span style="color: #ef4444; font-weight: bold;">X-Band Fighter</span>';
        if (p.emitter_id === 'missile_seeker_ku_band') emName = '<span style="color: #f97316; font-weight: bold;">Ku-Band Missile</span>';
        if (p.emitter_id === 'decoy_jammer_c_band') emName = '<span style="color: #a855f7;">C-Band Decoy</span>';

        rowsHtml += `
          <tr>
            <td>${(p.time_us / 1000).toFixed(2)} ms</td>
            <td>Ch ${p.channel} (${p.freq_ghz} GHz)</td>
            <td>${p.aoa_deg}°</td>
            <td>${p.pulse_width_us} µs</td>
            <td>${p.snr_db} dB</td>
            <td>${emName}</td>
          </tr>
        `;
      });
    }
    this.tableBody.innerHTML = rowsHtml;
  }
}
