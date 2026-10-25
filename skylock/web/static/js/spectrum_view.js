/**
 * Quadrant 2: 0-18 GHz Spectrum Waterfall & 360-Channel Matrix View.
 * Displays:
 * - IEEE Band breakdown across 0-18 GHz.
 * - 360 discrete channel cells.
 * - Currently tuned channel (ct) in neon green with VCO lock indicator.
 * - 20-channel sub-band focus bracket.
 * - Rolling microsecond waterfall canvas showing pulse history.
 */

class SpectrumMatrixView {
  constructor(gridContainerId, waterfallCanvasId) {
    this.gridContainer = document.getElementById(gridContainerId);
    this.waterfallCanvas = document.getElementById(waterfallCanvasId);
    this.ctx = this.waterfallCanvas.getContext('2d');
    this.cells = [];
    this.waterfallHistory = [];
    this.maxHistory = 60;

    this.initGrid();
    this.initCanvasResize();
  }

  initGrid() {
    this.gridContainer.innerHTML = '';
    // Create 360 channel cells (displayed in 10 rows of 36 channels or 36 columns)
    for (let i = 1; i <= 360; i++) {
      const cell = document.createElement('div');
      cell.className = 'channel-cell';
      cell.dataset.channel = i;
      cell.title = `Ch ${i} (${((i * 50) / 1000).toFixed(2)} GHz)`;
      this.gridContainer.appendChild(cell);
      this.cells.push(cell);
    }
  }

  initCanvasResize() {
    const resize = () => {
      const rect = this.waterfallCanvas.parentElement.getBoundingClientRect();
      this.waterfallCanvas.width = rect.width * window.devicePixelRatio;
      this.waterfallCanvas.height = 140 * window.devicePixelRatio;
      this.ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
      this.width = rect.width;
      this.height = 140;
    };
    window.addEventListener('resize', resize);
    setTimeout(resize, 50);
  }

  render(state) {
    const activeScanner = state.active_scanner || {};
    const tunedCh = activeScanner.current_channel || 1;
    const focusSubBand = activeScanner.current_sub_band || 1;
    const minFocusCh = (focusSubBand - 1) * 20 + 1;
    const maxFocusCh = focusSubBand * 20;

    const intercepted = activeScanner.intercepted_pdw;
    const burstCh = intercepted ? intercepted.channel : null;

    // 1. Update 360-Channel Grid
    for (let i = 1; i <= 360; i++) {
      const cell = this.cells[i - 1];
      if (!cell) continue;

      let cls = 'channel-cell';
      if (i === tunedCh) {
        cls += ' tuned';
      } else if (i === burstCh) {
        cls += ' burst';
      } else if (i >= minFocusCh && i <= maxFocusCh) {
        cls += ' in-focus-band';
      }
      cell.className = cls;
    }

    // 2. Update Waterfall History
    this.waterfallHistory.unshift({
      tunedCh: tunedCh,
      focusSubBand: focusSubBand,
      burstCh: burstCh,
      mode: activeScanner.operating_mode,
    });
    if (this.waterfallHistory.length > this.maxHistory) {
      this.waterfallHistory.pop();
    }

    this.renderWaterfall();
  }

  renderWaterfall() {
    const ctx = this.ctx;
    const w = this.width || this.waterfallCanvas.clientWidth;
    const h = this.height || 140;
    if (!w || !h) return;

    ctx.fillStyle = '#05080e';
    ctx.fillRect(0, 0, w, h);

    const rowHeight = h / this.maxHistory;
    const colWidth = w / 360;

    this.waterfallHistory.forEach((row, rowIndex) => {
      const y = rowIndex * rowHeight;

      // Draw focus sub-band bracket
      const startX = ((row.focusSubBand - 1) * 20) * colWidth;
      const bandWidth = 20 * colWidth;
      ctx.fillStyle = (row.mode === 'FOCUS') ? 'rgba(6, 182, 212, 0.15)' : 'rgba(255, 255, 255, 0.05)';
      ctx.fillRect(startX, y, bandWidth, rowHeight);

      // Draw tuned channel dot
      const tunedX = (row.tunedCh - 1) * colWidth;
      ctx.fillStyle = '#10b981';
      ctx.fillRect(tunedX, y, Math.max(2, colWidth), rowHeight);

      // Draw intercepted burst
      if (row.burstCh) {
        const burstX = (row.burstCh - 1) * colWidth;
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(burstX, y, Math.max(3, colWidth * 2), rowHeight);
      }
    });
  }
}
