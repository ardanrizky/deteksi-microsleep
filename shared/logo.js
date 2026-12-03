(() => {
  const mark = '<svg class="brand-symbol" viewBox="0 0 120 70" role="img" aria-label="DontBlink"><g class="logo-frame" fill="none" stroke="currentColor" stroke-width="5" stroke-linecap="round"><path d="M3 19V9a6 6 0 0 1 6-6h17M94 3h17a6 6 0 0 1 6 6v10M3 51v10a6 6 0 0 0 6 6h17m68 0h17a6 6 0 0 0 6-6V51"/></g><g class="logo-eye"><path class="logo-lid" d="M14 35Q60 2 106 35Q60 68 14 35Z" fill="none" stroke="currentColor" stroke-width="5" stroke-linejoin="round"/><circle class="logo-iris" cx="60" cy="35" r="13" fill="currentColor"/><circle cx="64" cy="30" r="4" fill="#fff"/></g><g class="logo-zzz" fill="currentColor" font-family="Arial,sans-serif" font-weight="800"><text class="logo-z logo-z-one" x="87" y="18" font-size="13">z</text><text class="logo-z logo-z-two" x="101" y="13" font-size="11">z</text></g></svg>';
  const html = document.documentElement;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const headerLogo = '<a class="brand" data-brand-logo><span class="brand-mark" data-brand-mark></span><span class="brand-copy"><strong>Dont<span class="brand-accent">Blink</span></strong></span></a>';

  function fillMarks(root = document) {
    root.querySelectorAll('[data-brand-mark]').forEach((el) => { el.innerHTML = mark; });
  }

  function endIntro(overlay, brand) {
    overlay?.remove();
    brand?.classList.remove('intro-brand-hidden');
    html.classList.remove('intro-active');
  }

  fillMarks();
  if (!html.classList.contains('intro-active')) return;

  async function runIntro() {
    let overlay;
    let brand;
    const timeout = window.setTimeout(() => endIntro(overlay, brand), 3000);
    try {
      if (reducedMotion) return endIntro(null, null);
      if (document.fonts?.ready) await document.fonts.ready;
      await new Promise((resolve) => requestAnimationFrame(resolve));
      brand = document.querySelector('.topbar [data-brand-logo]');
      if (!brand) return endIntro(null, null);
      const target = brand.getBoundingClientRect();
      if (!target.width || !target.height) return endIntro(null, brand);
      overlay = document.createElement('div');
      overlay.className = 'brand-intro-overlay';
      overlay.setAttribute('aria-hidden', 'true');
      overlay.innerHTML = `<div class="brand-intro-moving">${headerLogo.replace('href="../index.html"', '')}</div>`;
      document.body.append(overlay);
      const moving = overlay.querySelector('.brand-intro-moving .brand');
      fillMarks(overlay);
      brand.classList.add('intro-brand-hidden');
      const base = moving.getBoundingClientRect();
      const centerX = window.innerWidth / 2 - (base.left + base.width / 2);
      const centerY = window.innerHeight / 2 - (base.top + base.height / 2);
      const scaleUp = Math.min(window.innerWidth * 0.8 / base.width, window.innerHeight * 0.4 / base.height, 3.5);
      moving.style.transform = `translate(${centerX}px, ${centerY}px) scale(${scaleUp})`;
      await new Promise((resolve) => window.setTimeout(resolve, 600));
      moving.getBoundingClientRect();
      const destination = brand.getBoundingClientRect();
      const destinationX = destination.left + destination.width / 2 - (base.left + base.width / 2);
      const destinationY = destination.top + destination.height / 2 - (base.top + base.height / 2);
      const scaleDown = destination.width / base.width;
      overlay.classList.add('is-leaving');
      await moving.animate([
        { transform: moving.style.transform },
        { transform: `translate(${destinationX}px, ${destinationY}px) scale(${scaleDown})` },
      ], { duration: 1100, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'forwards' }).finished;
      window.clearTimeout(timeout);
      endIntro(overlay, brand);
    } catch {
      window.clearTimeout(timeout);
      endIntro(overlay, brand);
    }
  }

  runIntro();
})();
