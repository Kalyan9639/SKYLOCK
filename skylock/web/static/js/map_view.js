/**
 * Quadrant 1: 2D Tactical Battlefield Map Visualizer.
 * Renders an intuitive "God's-Eye View" of combat:
 * - Friendly aircraft at center with wing orientation.
 * - Hostile emitters (X-Band Fighter, C-Band Decoy Jammer, S-Band Acquisition Radar).
 * - Incoming pop-up Ku-Band Missile closing in with danger warning.
 * - Receiver's scanning spotlight beam showing active listening angle and Burst-Lock.
 */

class TacticalMapView {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.lastState = null;
    this.sweepAngle = 0;
    this.initCanvasResize();
  }

  initCanvasResize() {
    const resize = () => {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      this.canvas.width = rect.width * window.devicePixelRatio;
      this.canvas.height = rect.height * window.devicePixelRatio;
      this.ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
      this.width = rect.width;
      this.height = rect.height;
      if (this.lastState) this.render(this.lastState);
    };
    window.addEventListener('resize', resize);
    setTimeout(resize, 50);
  }

  render(state) {
    this.lastState = state;
    const ctx = this.ctx;
    const w = this.width || this.canvas.clientWidth;
    const h = this.height || this.canvas.clientHeight;
    if (!w || !h) return;

    ctx.clearRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2;
    const maxRadius = Math.min(cx, cy) * 0.85;

    // 1. Draw Range Rings & Crosshairs
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.8)';
    ctx.lineWidth = 1;
    [0.3, 0.6, 0.9].forEach(factor => {
      ctx.beginPath();
      ctx.arc(cx, cy, maxRadius * factor, 0, Math.PI * 2);
      ctx.stroke();
    });

    // Azimuth grid lines
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.4)';
    ctx.beginPath();
    ctx.moveTo(cx - maxRadius, cy);
    ctx.lineTo(cx + maxRadius, cy);
    ctx.moveTo(cx, cy - maxRadius);
    ctx.lineTo(cx, cy + maxRadius);
    ctx.stroke();

    // 2. Draw Active Receiver Listening Beam / Spotlight
    const activeScanner = state.active_scanner || {};
    const currentSubBand = activeScanner.current_sub_band || 1;
    const isBurstLock = (activeScanner.operating_mode === 'FOCUS');

    // Approximate bearing of active sub-band or intercepted pulse
    let targetAngleDeg = (currentSubBand - 1) * 20.0;
    if (activeScanner.intercepted_pdw && activeScanner.intercepted_pdw.aoa_deg !== undefined) {
      targetAngleDeg = activeScanner.intercepted_pdw.aoa_deg;
    }

    const rad = (targetAngleDeg - 90) * (Math.PI / 180);
    const beamSpread = isBurstLock ? 0.22 : 0.40;

    const grad = ctx.createRadialGradient(cx, cy, 10, cx, cy, maxRadius);
    if (isBurstLock) {
      grad.addColorStop(0, 'rgba(16, 185, 129, 0.4)');
      grad.addColorStop(1, 'rgba(16, 185, 129, 0.0)');
    } else {
      grad.addColorStop(0, 'rgba(6, 182, 212, 0.25)');
      grad.addColorStop(1, 'rgba(6, 182, 212, 0.0)');
    }

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, maxRadius, rad - beamSpread, rad + beamSpread);
    ctx.closePath();
    ctx.fill();

    // 3. Draw Threat Emitters
    const emitters = (state.battlefield && state.battlefield.emitters) || [];
    emitters.forEach(em => {
      if (!em.is_active) return;

      const emRad = (em.aoa_deg - 90) * (Math.PI / 180);
      const dist = maxRadius * em.distance;
      const ex = cx + Math.cos(emRad) * dist;
      const ey = cy + Math.sin(emRad) * dist;

      // Pulse wave animation for decoys or active threats
      const pulsePhase = (Date.now() / 400) % 1.0;
      ctx.strokeStyle = em.color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(ex, ey, 8 + pulsePhase * 16, 0, Math.PI * 2);
      ctx.stroke();

      // Threat marker icon
      ctx.fillStyle = em.color;
      ctx.beginPath();
      if (em.id === 'missile_seeker_ku_band') {
        // Red triangle for missile
        ctx.moveTo(ex, ey - 8);
        ctx.lineTo(ex + 7, ey + 6);
        ctx.lineTo(ex - 7, ey + 6);
      } else if (em.is_decoy) {
        // Purple diamond for jammer
        ctx.moveTo(ex, ey - 7);
        ctx.lineTo(ex + 7, ey);
        ctx.lineTo(ex, ey + 7);
        ctx.lineTo(ex - 7, ey);
      } else {
        // Circle for radar
        ctx.arc(ex, ey, 6, 0, Math.PI * 2);
      }
      ctx.closePath();
      ctx.fill();

      // Threat label
      ctx.fillStyle = '#f1f5f9';
      ctx.font = '10px monospace';
      ctx.fillText(em.name.split(' (')[0], ex + 10, ey - 4);

      ctx.fillStyle = em.color;
      ctx.font = '9px monospace';
      ctx.fillText(em.band, ex + 10, ey + 8);

      // Trajectory vector line for incoming missile
      if (em.id === 'missile_seeker_ku_band') {
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.6)';
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });

    // 4. Draw Friendly Aircraft at Center (Jet Silhouette)
    ctx.save();
    ctx.translate(cx, cy);

    // Jet fuselage & wings
    ctx.fillStyle = '#06b6d4';
    ctx.shadowColor = '#06b6d4';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(0, -12); // nose
    ctx.lineTo(3, -2);
    ctx.lineTo(14, 4);  // right wing tip
    ctx.lineTo(14, 6);
    ctx.lineTo(3, 4);
    ctx.lineTo(2, 10);
    ctx.lineTo(6, 12);  // right stabilizer
    ctx.lineTo(6, 14);
    ctx.lineTo(0, 12);  // tail
    ctx.lineTo(-6, 14);
    ctx.lineTo(-6, 12);
    ctx.lineTo(-2, 10);
    ctx.lineTo(-3, 4);
    ctx.lineTo(-14, 6);
    ctx.lineTo(-14, 4); // left wing tip
    ctx.lineTo(-3, -2);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }
}
