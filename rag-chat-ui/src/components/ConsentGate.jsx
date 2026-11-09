import { useState } from 'react';
import { consentStrings } from '../i18n/consentStrings.js';

const STORAGE_KEY = 'chatbot-training-consent-v2';

function hasStoredConsent() {
  try {
    return localStorage.getItem(STORAGE_KEY) === 'granted';
  } catch {
    return false;
  }
}

// Shows the consent screen first; the children (the chatbot) are rendered only after the
// user ticks the checkbox and continues.
export default function ConsentGate({ children }) {
  const [granted, setGranted] = useState(hasStoredConsent);
  const [checked, setChecked] = useState(false);

  if (granted) return children;

  const accept = () => {
    try {
      localStorage.setItem(STORAGE_KEY, 'granted');
    } catch {
      // storage unavailable: consent only lasts for this page visit
    }
    setGranted(true);
  };

  return (
    <div className="consent-screen">
      <form
        className="consent-card"
        onSubmit={(e) => {
          e.preventDefault();
          if (checked) accept();
        }}
      >
        <h1>{consentStrings.title}</h1>
        <p>{consentStrings.body}</p>
        <div className="consent-disclaimer" role="note">
          <strong>{consentStrings.disclaimerTitle}:</strong> {consentStrings.disclaimer}
        </div>
        <label className="consent-check">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => setChecked(e.target.checked)}
          />
          <span>{consentStrings.checkbox}</span>
        </label>
        <button type="submit" className="consent-btn" disabled={!checked}>
          {consentStrings.button}
        </button>
      </form>
    </div>
  );
}
