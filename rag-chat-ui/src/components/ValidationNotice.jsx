import { ShieldAlert } from 'lucide-react';

// Permanent reminder at the bottom of the side panel (App.jsx) that the chatbot's answers must be
// checked against the official pages before anyone relies on them. It has no close
// button on purpose: it stays visible for every chat. On narrow screens the side panel
// becomes a strip above the chat (see .side-panel in index.css). Texts: validationTitle and
// validationText in src/i18n/strings.js.
function ValidationNotice({ t }) {
  return (
    <div className="validation-notice" role="note" aria-label={t.validationTitle}>
      <div className="validation-notice-title">
        <ShieldAlert size={15} aria-hidden="true" />
        <span>{t.validationTitle}</span>
      </div>
      <p className="validation-notice-text">{t.validationText}</p>
    </div>
  );
}

export default ValidationNotice;
