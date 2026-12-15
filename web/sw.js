// Service worker de Cervantes-GPT: guarda todo en el teléfono para funcionar sin internet.
const VERSION = '2e6fc9c47b';
const CACHE = 'cervantes-gpt-' + VERSION;
const FILES = [
  "./",
  "index.html",
  "manifest.webmanifest",
  "model.json",
  "log.json",
  "fonts/im-fell-dw-pica-latin-400-italic.woff2",
  "fonts/im-fell-dw-pica-latin-400-normal.woff2",
  "fonts/inter-latin-400-normal.woff2",
  "fonts/inter-latin-600-normal.woff2",
  "fonts/inter-latin-800-normal.woff2",
  "fonts/jetbrains-mono-latin-400-normal.woff2",
  "fonts/jetbrains-mono-latin-600-normal.woff2",
  "icons/apple-touch-icon.png",
  "icons/favicon-32.png",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "icons/maskable-512.png"
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k.startsWith('cervantes-gpt-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  if (req.mode === 'navigate') {
    // Abrir la app: primero lo guardado (instantáneo y sin conexión); se actualiza en segundo plano.
    e.respondWith(caches.match(new URL('index.html', self.registration.scope).href).then(hit => {
      const net = fetch(req).then(r => { if (r.ok) caches.open(CACHE).then(c => c.put(new URL('index.html', self.registration.scope).href, r.clone())); return r; }).catch(() => hit);
      return hit || net;
    }));
    return;
  }
  e.respondWith(caches.match(req, { ignoreSearch: true }).then(hit => hit || fetch(req).then(r => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(req, copy)); }
    return r;
  })));
});
