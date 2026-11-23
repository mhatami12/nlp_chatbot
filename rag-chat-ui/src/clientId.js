// A random id for this browser, sent as X-Client-ID with every question. The server's question
// limit (src/api/rate_limit.py) counts per IP address plus this id, so people who share one IP
// address (a seminar on eduroam) each get their own limit. Not a login: it only tells browsers apart.
const STORAGE_KEY = 'chatbot-client-id';

function randomId() {
  // crypto.getRandomValues also works on plain http, unlike crypto.randomUUID
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

let fallbackId = null;

export function getClientId() {
  try {
    let id = localStorage.getItem(STORAGE_KEY);
    if (!id) {
      id = randomId();
      localStorage.setItem(STORAGE_KEY, id);
    }
    return id;
  } catch {
    // storage unavailable (private window, blocked site data): one id for this page visit
    fallbackId = fallbackId || randomId();
    return fallbackId;
  }
}
