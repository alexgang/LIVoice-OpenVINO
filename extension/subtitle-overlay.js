/**
 * subtitle-overlay.js — Non-intrusive draggable translucent subtitle bar.
 */
(() => {
  const ID = '__livoice_simul_overlay__';
  if (window.__livoiceOverlayReady) return;
  window.__livoiceOverlayReady = true;

  let el = document.getElementById(ID);
  if (!el) {
    el = document.createElement('div');
    el.id = ID;
    Object.assign(el.style, {
      position: 'fixed',
      left: '50%',
      bottom: '48px',
      transform: 'translateX(-50%)',
      maxWidth: '78vw',
      minWidth: '220px',
      padding: '10px 18px',
      borderRadius: '10px',
      background: 'rgba(15, 23, 42, 0.84)',
      color: '#F8FAFC',
      fontSize: '20px',
      lineHeight: '1.45',
      fontFamily: '"Microsoft YaHei UI", system-ui, sans-serif',
      textAlign: 'center',
      zIndex: '2147483647',
      boxShadow: '0 6px 24px rgba(0, 0, 0, 0.45)',
      cursor: 'move',
      userSelect: 'none',
      display: 'none',
      pointerEvents: 'auto',
    });
    document.body.appendChild(el);

    let dragging = false;
    let dx = 0;
    let dy = 0;
    el.addEventListener('mousedown', (e) => {
      dragging = true;
      const r = el.getBoundingClientRect();
      el.style.transform = 'none';
      el.style.left = `${r.left}px`;
      el.style.top = `${r.top}px`;
      el.style.bottom = 'auto';
      dx = e.clientX - r.left;
      dy = e.clientY - r.top;
    });
    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      el.style.left = `${Math.max(0, e.clientX - dx)}px`;
      el.style.top = `${Math.max(0, e.clientY - dy)}px`;
    });
    window.addEventListener('mouseup', () => { dragging = false; });
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (!msg || msg.target !== 'overlay') return;
    el.textContent = msg.text || '';
    el.style.display = msg.visible && msg.text ? 'block' : 'none';
  });
})();
